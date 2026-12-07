import { create } from "zustand";
import { ApiError, apiClient, createEmptyAgentFeed, normalizeAgentFeed } from "../services/apiClient";
import {
  exitApp, focusMainWindow, getBackendState, getHotkeyStatuses as getHotkeyStatusesNative, isTauriEnv, listenBackendState, listenHudVisibility,
  setHudVisible, updateHotkeys as updateHotkeysNative,
} from "../services/tauriBridge";
import { EventStreamClient } from "../services/wsClient";
import type {
  AgentFeedState, BackendState, EngineStatus, ExtensionModuleInfo, GameProcessStatus, HotkeyStatus, LogEntry, MatchState,
  SavedMatchSession, SeasonCatalog, ThemeMode, ToolSwitches, UserPreferences, WsEnvelope,
} from "../types/api";
import type { StudioTabId } from "../types/studio";
import { formatError } from "../utils/format";
import { usePreviewStore } from "./previewStore";
const INITIAL_GAME: GameProcessStatus = {
  detected: false, process_running: false, window_found: false, window_minimized: false, is_foreground: false,
  // 未拿到后端真实检测结果前，绝不假装“管理员已就绪”
  is_admin: false, pid: null, hwnd: null, window_title: null, width: 0, height: 0, client_x: 0, client_y: 0, win_x: 0, win_y: 0, win_width: 0, win_height: 0,
  message: "正在检测《崩坏：星穹铁道》...", checked_at: 0,
};
const INITIAL_ENGINE: EngineStatus = { state: "idle", text: "待机", dry_run: false, can_start: false, block_reason: "未检测到《崩坏：星穹铁道》" };
const INITIAL_MATCH: MatchState = {
  stage: "", phase: "", round: 0, gold: 0, interest: 0, hp: 100, streak: 0, level: 0, board_count: 0, board_cap: 0,
  bench_count: 0, bench_cap: 9, partner: "", partner_name: "", match_bosses: [null, null, null], current_boss: "", enemy_affixes: [], action_hint: "",
  field_units: [], bench_units: [], active_bonds: [], shop_slots: [], shop_highlights: {}, gold_history: [], updated_at: 0,
};
const INITIAL_PREFS: UserPreferences = {
  theme: "dark", auto_show_hud: true, hud_shop_highlight: true, exit_with_game: false, hotkeys: { toggle_run: "F7", capture: "F8", toggle_hud: "F9", emergency_abort: "Shift+Escape" },
};
const INITIAL_TOOLS: ToolSwitches = { enable_wrench_guard: true, enable_furnace_reforge: true };
const INITIAL_BACKEND_STATE: BackendState = { state: "idle" };
/** Agent 推流空态：无 Agent 时 HUD 保持原对局界面 100% 原样，绝不渲染空壳区块 */
const INITIAL_AGENT_FEED: AgentFeedState = createEmptyAgentFeed();
let wsClient: EventStreamClient | null = null;
let hydrateInFlight: Promise<boolean> | null = null;
let fallbackPollTimer: number | null = null;
let fallbackPollInFlight = false;
let hudListenerAttached = false;
let backendListenerAttached = false;
let lastSyncedHotkeysJson: string | null = null;
let toastTimer: number | null = null;
/** 冷启动只应用一次 auto_show_hud：WS 重连触发 hydrateAll 时不得覆盖用户手动 F9 隐藏 */
let autoShowHudApplied = false;
/** 用户通过 F9 或命令面板显式隐藏悬浮窗的标记，防止 Agent 接管推流反复强弹 */
let hudUserHidden = false;
let lastAgentTakeover = false;
let lastQuotaReached = false;
/** 鉴权失败（401/unauthorized）只提示一次，避免轮询兜底反复弹同一个错误 */
let authErrorNotified = false;
/** 「游戏关闭后退出程序」的退出请求幂等标记，防止 game.closed 重复投递导致重复退出流程 */
let exitWithGameRequested = false;
let wishlistSeq = 0;
let wishlistBaseline: string[] | null = null;
const pendingWeightTimers = new Map<string, number>();
const committedWeights = new Map<string, number>();
const weightRequestSeq = new Map<string, number>();
const DRY_RUN_STORAGE_KEY = "cw_test_mode";
const TARGET_MATCHES_STORAGE_KEY = "cw_target_matches";
const readInitialDryRun = (): boolean => { try { return window.localStorage.getItem(DRY_RUN_STORAGE_KEY) === "true"; } catch { return false; } };
const readInitialTargetMatches = (): number => { try { const n = Number(window.localStorage.getItem(TARGET_MATCHES_STORAGE_KEY) || "0"); return Number.isFinite(n) && n >= 0 ? Math.min(999, Math.trunc(n)) : 0; } catch { return 0; } };
export interface AppState {
  apiConnected: boolean; activeTab: string; studioSubTab: StudioTabId; logDrawerOpen: boolean; cmdPaletteOpen: boolean; hudVisible: boolean; toast: string | null;
  gameStatus: GameProcessStatus; engineStatus: EngineStatus; matchState: MatchState; seasonCatalog: SeasonCatalog | null; preferences: UserPreferences;
  tools: ToolSwitches; logs: LogEntry[]; extensions: ExtensionModuleInfo[]; backendState: BackendState; hotkeyStatuses: HotkeyStatus[];
  agentFeed: AgentFeedState;
  savedSession: SavedMatchSession | null;
  dryRunMode: boolean;
  targetMatches: number;
  pendingAction: string | null;
  setDryRunMode: (enabled: boolean) => void;
  setTargetMatches: (count: number) => void;
  refreshSavedSession: () => Promise<void>;
  resumeSavedSession: () => Promise<void>;
  deleteSavedSession: () => Promise<void>;
  bootstrap: () => Promise<void>; setActiveTab: (tab: string) => void; setStudioSubTab: (sub: StudioTabId) => void; openStudioTab: (sub?: StudioTabId) => void; setLogDrawerOpen: (open: boolean) => void; setCmdPaletteOpen: (open: boolean) => void;
  showToast: (msg: string) => void; clearToast: () => void; clearLogs: () => void;
  recheckGame: () => Promise<void>; toggleRun: () => Promise<void>; stopRun: () => Promise<void>; emergencyAbort: () => Promise<void>;
  captureOnce: () => Promise<void>; toggleHud: () => Promise<void>; releaseAgentTakeover: () => Promise<void>; setTheme: (theme: ThemeMode) => Promise<void>;
  updatePreferences: (patch: Partial<UserPreferences>) => Promise<void>; updateTools: (patch: Partial<ToolSwitches>) => Promise<void>;
  refreshHotkeyStatuses: () => Promise<void>; updateHotkeys: (patch: Record<string, string>) => Promise<void>;
  toggleWishlistHero: (heroName: string) => Promise<void>;
  updateWeight: (kind: "environment" | "strategy", title: string, value: number) => Promise<void>;
}
const applyThemeAttr = (theme: ThemeMode): void => { document.documentElement.setAttribute("data-theme", theme); };
export const useAppStore = create<AppState>((set, get) => {
  const toast = (msg: string): void => get().showToast(msg);
  const toastError = (e: unknown, fallback: string): void => get().showToast(formatError(e, fallback));
  /** 统一消费 set_hud_visible 的 { visible, reason }：失败时把原因透出为 Toast，绝不用真值判断谎报「已显示」 */
  const applyHudResult = (res: { visible: boolean; reason?: string }): void => { set({ hudVisible: res.visible }); if (!res.visible && res.reason) toast(res.reason); };
  const requestHud = (visible: boolean): void => { void setHudVisible(visible).then(applyHudResult).catch(() => {}); };
  const applyAutoShowHudOnce = (visible: boolean): void => { if (autoShowHudApplied) return; autoShowHudApplied = true; requestHud(visible); };
  const stopFallbackPoll = (): void => { if (fallbackPollTimer === null) return; window.clearInterval(fallbackPollTimer); fallbackPollTimer = null; };
  const applySnapshot = (data: Partial<AppState>): void => set({ apiConnected: true, ...data });
  const checkQuotaReached = (nextEngine: EngineStatus): void => {
    if (nextEngine.quota_reached) {
      if (!lastQuotaReached) {
        lastQuotaReached = true;
        toast(`已达到设定局数 (${nextEngine.matches_started ?? 0}/${nextEngine.target_matches ?? 0})，已自动暂停`);
      }
    } else {
      lastQuotaReached = false;
    }
  };
  /** 鉴权类失败必须作为可见错误提示透出（401/unauthorized 绝不静默降级成"等待连接"） */
  const reportAuthFailure = (e: unknown): void => {
    if (!(e instanceof ApiError) || !e.unauthorized || authErrorNotified) return;
    authErrorNotified = true;
    get().showToast(e.message);
  };
  /** 游戏进程关闭事件：仅在用户开启「游戏关闭时退出程序」时退出桌面端 */
  const onGameClosed = (): void => {
    if (exitWithGameRequested || !get().preferences.exit_with_game) return;
    exitWithGameRequested = true;
    void exitApp().catch(() => { exitWithGameRequested = false; get().showToast("游戏已关闭，但自动退出失败，请手动关闭桌面端"); });
  };
  /** 全量水合：次要端点失败不将主应用判为离线，仅核心端点全部失败才判离线 */
  const hydrateAll = async (): Promise<boolean> => {
    if (hydrateInFlight) return hydrateInFlight;
    hydrateInFlight = (async () => {
      try {
        const [gameRes, engRes, matchRes, catRes, prefsRes, toolsRes, logsRes, extRes, feedRes, sessRes] = await Promise.allSettled([
          apiClient.getGameStatus(true),
          apiClient.getEngineStatus(),
          apiClient.getMatchState(),
          apiClient.getSeasonCatalog(),
          apiClient.getPreferences(),
          apiClient.getToolSwitches(),
          apiClient.getLogs(80),
          apiClient.getExtensions(),
          apiClient.getAgentFeed(),
          apiClient.getSavedSession(),
        ]);
        const coreFailed = gameRes.status === "rejected" && engRes.status === "rejected" && matchRes.status === "rejected";
        if (coreFailed) {
          if (!wsClient?.isConnected()) set({ apiConnected: false });
          reportAuthFailure(engRes.reason);
          reportAuthFailure(gameRes.reason);
          return false;
        }
        const patch: Partial<AppState> = {};
        if (gameRes.status === "fulfilled") patch.gameStatus = gameRes.value;
        if (engRes.status === "fulfilled") {
          patch.engineStatus = engRes.value;
          checkQuotaReached(engRes.value);
        }
        if (matchRes.status === "fulfilled") patch.matchState = matchRes.value;
        if (catRes.status === "fulfilled") patch.seasonCatalog = catRes.value;
        if (prefsRes.status === "fulfilled") {
          const prefs = prefsRes.value;
          applyThemeAttr(prefs.theme);
          patch.preferences = prefs;
          const nextHotkeysJson = JSON.stringify(prefs.hotkeys ?? {});
          if (isTauriEnv() && prefs.hotkeys && nextHotkeysJson !== lastSyncedHotkeysJson) {
            lastSyncedHotkeysJson = nextHotkeysJson;
            void updateHotkeysNative(prefs.hotkeys)
              .then((statuses) => { if (statuses.length > 0) set({ hotkeyStatuses: statuses }); })
              .catch(() => {});
          }
          applyAutoShowHudOnce(prefs.auto_show_hud);
        }
        if (toolsRes.status === "fulfilled") patch.tools = toolsRes.value;
        if (logsRes.status === "fulfilled") patch.logs = logsRes.value.logs;
        if (extRes.status === "fulfilled") patch.extensions = extRes.value.extensions;
        if (feedRes.status === "fulfilled") patch.agentFeed = feedRes.value;
        if (sessRes.status === "fulfilled") patch.savedSession = sessRes.value;
        applySnapshot(patch);
        authErrorNotified = false;
        return true;
      } finally { hydrateInFlight = null; }
    })();
    return hydrateInFlight;
  };
  /** 当 WebSocket 尚未建立或被代理阻断时启用轻量 HTTP/IPC 轮询兜底，WS 恢复后自动停用 */
  const ensureFallbackPoll = (): void => {
    if (fallbackPollTimer !== null) return;
    fallbackPollTimer = window.setInterval(() => {
      if (wsClient?.isConnected()) { stopFallbackPoll(); return; }
      if (fallbackPollInFlight) return;
      if (!get().seasonCatalog) { void hydrateAll(); return; }
      fallbackPollInFlight = true;
      void Promise.allSettled([
        apiClient.getGameStatus(false),
        apiClient.getEngineStatus(),
        apiClient.getMatchState(),
        apiClient.getAgentFeed(),
        apiClient.getLogs(80),
      ])
        .then(([gameRes, engRes, matchRes, feedRes, logsRes]) => {
          const coreFailed = gameRes.status === "rejected" && engRes.status === "rejected" && matchRes.status === "rejected";
          if (coreFailed) {
            if (!wsClient?.isConnected()) set({ apiConnected: false });
            reportAuthFailure(engRes.reason);
            return;
          }
          const patch: Partial<AppState> = {};
          if (gameRes.status === "fulfilled") patch.gameStatus = gameRes.value;
          if (engRes.status === "fulfilled") {
            patch.engineStatus = engRes.value;
            checkQuotaReached(engRes.value);
          }
          if (matchRes.status === "fulfilled") patch.matchState = matchRes.value;
          if (feedRes.status === "fulfilled") patch.agentFeed = feedRes.value;
          if (logsRes.status === "fulfilled") patch.logs = logsRes.value.logs;
          applySnapshot(patch);
          if (engRes.status === "fulfilled" && engRes.value.state === "running") {
            usePreviewStore.getState().bump();
          }
        })
        .finally(() => { fallbackPollInFlight = false; });
    }, 1500);
  };
  const engineOp = async (fn: () => Promise<EngineStatus>, okMsg: string, errMsg: string): Promise<void> => {
    try { set({ engineStatus: await fn() }); toast(okMsg); } catch (e) { toastError(e, errMsg); }
  };
  const releaseFallback = (): void => { wsClient?.reconnectNow(); ensureFallbackPoll(); };
  const refreshCatalogAndTools = (): void => {
    void Promise.allSettled([apiClient.getSeasonCatalog(), apiClient.getToolSwitches()]).then(([catRes, toolsRes]) => {
      const patch: Partial<AppState> = {};
      if (catRes.status === "fulfilled") patch.seasonCatalog = catRes.value;
      if (toolsRes.status === "fulfilled") patch.tools = toolsRes.value;
      if (Object.keys(patch).length > 0) set(patch);
    });
  };
  const onBootstrap = (raw: unknown): void => {
    const data = raw as {
      game_status: GameProcessStatus; engine_status: EngineStatus; match_state: MatchState; preferences: UserPreferences; tools: ToolSwitches; logs: LogEntry[];
      /** 可选字段：旧后端不返回时保持既有 agentFeed 不变（向下兼容） */
      agent_feed?: unknown;
    };
    applyThemeAttr(data.preferences.theme);
    checkQuotaReached(data.engine_status);
    applySnapshot({
      gameStatus: data.game_status, engineStatus: data.engine_status, matchState: data.match_state, preferences: data.preferences,
      tools: data.tools, logs: data.logs || [], ...(data.agent_feed ? { agentFeed: normalizeAgentFeed(data.agent_feed) } : {}),
    });
    applyAutoShowHudOnce(data.preferences.auto_show_hud);
    if (!get().seasonCatalog) {
      void Promise.all([apiClient.getSeasonCatalog(), apiClient.getExtensions()])
        .then(([catalog, extResp]) => set({ seasonCatalog: catalog, extensions: extResp.extensions }))
        .catch(() => {});
    }
  };
  const onAgentFeed = (raw: unknown): void => {
    const nextFeed = normalizeAgentFeed(raw);
    const takeoverNow = nextFeed.takeover === true;
    if (takeoverNow && !lastAgentTakeover) {
      hudUserHidden = false;
    }
    lastAgentTakeover = takeoverNow;
    applySnapshot({ agentFeed: nextFeed });
    const st = get();
    const active = takeoverNow || nextFeed.entries.length > 0 ||
      Boolean(nextFeed.latest_thinking || nextFeed.latest_next_plan || nextFeed.latest_output);
    if (active && st.preferences.auto_show_hud && st.gameStatus.detected && !st.hudVisible && !hudUserHidden) {
      void setHudVisible(true).then((res) => { if (res.visible) set({ hudVisible: true }); }).catch(() => {});
    }
  };
  const SIMPLE_TOPICS: Record<string, (data: unknown) => void> = {
    "game.status": (data) => applySnapshot({ gameStatus: data as GameProcessStatus }),
    "engine.status": (data) => {
      const next = data as EngineStatus;
      const prevState = get().engineStatus.state;
      checkQuotaReached(next);
      applySnapshot({ engineStatus: next });
      if (next.state === "idle" && prevState !== "idle") {
        void get().refreshSavedSession();
      }
    },
    "engine.state": (data) => applySnapshot({ matchState: data as MatchState }),
    "tools.updated": (data) => set({ tools: data as ToolSwitches }),
    "studio.updated": () => refreshCatalogAndTools(),
    "season.updated": () => refreshCatalogAndTools(),
    "engine.log": (data) => { const entry = data as LogEntry; set((s) => ({ logs: [entry, ...s.logs].slice(0, 300) })); },
    "engine.frame": (data) => usePreviewStore.getState().bump((data as { ts?: number })?.ts || Date.now()),
    "preferences.updated": (data) => { const prefs = data as UserPreferences; applyThemeAttr(prefs.theme); set({ preferences: prefs }); },
    // 游戏进程关闭（api/game_detector.py 发布）：是否随之退出由用户偏好 exit_with_game 决定
    "game.closed": () => onGameClosed(),
    "ui.focus_main": () => void focusMainWindow().catch(() => {}),
  };
  const onTopic = (env: WsEnvelope): void => {
    if (env.topic === "bootstrap") onBootstrap(env.data);
    else if (env.topic === "agent.feed") onAgentFeed(env.data);
    else SIMPLE_TOPICS[env.topic]?.(env.data);
  };
  return {
    apiConnected: false, activeTab: "home", studioSubTab: "account_profile", logDrawerOpen: false, cmdPaletteOpen: false, hudVisible: false, toast: null,
    gameStatus: INITIAL_GAME, engineStatus: INITIAL_ENGINE, matchState: INITIAL_MATCH, seasonCatalog: null,
    preferences: INITIAL_PREFS, tools: INITIAL_TOOLS, logs: [], extensions: [], backendState: INITIAL_BACKEND_STATE,
    hotkeyStatuses: [], agentFeed: INITIAL_AGENT_FEED, savedSession: null, dryRunMode: readInitialDryRun(), targetMatches: readInitialTargetMatches(), pendingAction: null,
    setDryRunMode: (enabled) => { try { window.localStorage.setItem(DRY_RUN_STORAGE_KEY, String(Boolean(enabled))); } catch {} set({ dryRunMode: Boolean(enabled) }); },
    setTargetMatches: (count) => {
      const clamped = Number.isFinite(count) ? Math.max(0, Math.min(999, Math.trunc(count))) : 0;
      try { window.localStorage.setItem(TARGET_MATCHES_STORAGE_KEY, String(clamped)); } catch {}
      set({ targetMatches: clamped });
    },
    showToast: (msg) => {
      if (toastTimer !== null) window.clearTimeout(toastTimer);
      set({ toast: msg });
      toastTimer = window.setTimeout(() => { toastTimer = null; if (get().toast === msg) set({ toast: null }); }, 3200);
    },
    clearToast: () => {
      if (toastTimer !== null) { window.clearTimeout(toastTimer); toastTimer = null; }
      set({ toast: null });
    },
    clearLogs: () => set({ logs: [] }),
    setActiveTab: (tab) => set({ activeTab: tab }),
    setStudioSubTab: (sub) => set({ studioSubTab: sub }),
    openStudioTab: (sub) => set((s) => ({ activeTab: "studio", studioSubTab: sub ?? s.studioSubTab })),
    setLogDrawerOpen: (open) => set({ logDrawerOpen: open }), setCmdPaletteOpen: (open) => set({ cmdPaletteOpen: open }),
    bootstrap: async () => {
      applyThemeAttr(get().preferences.theme);
      if (!hudListenerAttached) { hudListenerAttached = true; void listenHudVisibility((visible) => set({ hudVisible: visible })).catch(() => {}); }
      const applyBackendState = (next: BackendState): void => {
        set({ backendState: next });
        if (next.state === "ready") {
          void apiClient.syncAuthToken().then(() => {
            wsClient?.setUrl(apiClient.wsUrl());
            wsClient?.reconnectNow();
            void hydrateAll();
          }).catch(() => {});
        }
      };
      if (!backendListenerAttached) {
        backendListenerAttached = true;
        await listenBackendState(applyBackendState).catch(() => {});
        const initialBackend = await getBackendState().catch(() => null);
        if (initialBackend && get().backendState.state === "idle") {
          applyBackendState(initialBackend);
        }
      }
      await apiClient.syncAuthToken().catch(() => null);
      if (!wsClient) {
        wsClient = new EventStreamClient(apiClient.wsUrl());
        apiClient.onTokenChange(() => { wsClient?.setUrl(apiClient.wsUrl()); });
        wsClient.onConnectionChange((connected) => {
          // WS 断开时不立即判死，转入 HTTP/IPC 轮询兜底
          if (!connected) { ensureFallbackPoll(); return; }
          stopFallbackPoll();
          set({ apiConnected: true });
          void hydrateAll();
          void get().refreshHotkeyStatuses();
        });
        wsClient.onEvent(onTopic);
        wsClient.connect();
      }
      const ok = await hydrateAll();
      if (!ok || !wsClient.isConnected()) ensureFallbackPoll();
      await get().refreshHotkeyStatuses();
    },
    recheckGame: async () => {
      try {
        await apiClient.syncAuthToken().catch(() => null);
        if (!wsClient?.isConnected()) wsClient?.reconnectNow();
        const [status, eng] = await Promise.all([apiClient.recheckGameStatus(), apiClient.getEngineStatus()]);
        applySnapshot({ gameStatus: status, engineStatus: eng });
        if (!get().seasonCatalog) void hydrateAll();
        toast(status.detected ? status.message : "仍未检测到《崩坏：星穹铁道》");
      } catch (e) { set({ apiConnected: false }); releaseFallback(); toastError(e, "检测失败，正在重连本地服务..."); }
    },
    toggleRun: async () => {
      const { apiConnected, gameStatus, engineStatus, preferences, agentFeed, dryRunMode, targetMatches, pendingAction } = get();
      if (pendingAction || engineStatus.state === "starting" || engineStatus.state === "stopping") return;
      if (!apiConnected) return toast("正在连接本地后端服务，请稍候");
      if (!gameStatus.detected) return toast("请先启动《崩坏：星穹铁道》");
      if ((agentFeed.takeover === true || !engineStatus.can_start) && engineStatus.state === "idle") {
        return toast(engineStatus.block_reason || "Agent 正在接管操控，内置自动对局已隔离（请先释放接管）");
      }
      if (engineStatus.state === "idle" && !dryRunMode && !gameStatus.is_admin) {
        return toast("当前未以管理员身份运行，自动模式无法模拟键鼠（请以管理员重启或切换为测试模式）");
      }
      set({ pendingAction: "toggleRun" });
      try {
        if (engineStatus.state === "running") set({ engineStatus: await apiClient.pauseEngine() });
        else if (engineStatus.state === "paused") set({ engineStatus: await apiClient.resumeEngine() });
        else {
          set({ engineStatus: await apiClient.startEngine(dryRunMode, targetMatches) });
          if (preferences.auto_show_hud && !hudUserHidden) applyHudResult(await setHudVisible(true));
        }
      } catch (e) { toastError(e, "操作失败"); }
      finally { set({ pendingAction: null }); }
    },
    stopRun: () => engineOp(() => apiClient.stopEngine(), "已停止自动对局", "停止失败").finally(() => { void get().refreshSavedSession(); }),
    emergencyAbort: () => engineOp(() => apiClient.abortEngine(), "已执行紧急停止", "紧急停止失败").finally(() => { void get().refreshSavedSession(); }),
    refreshSavedSession: async () => {
      try { set({ savedSession: await apiClient.getSavedSession() }); }
      catch { /* 忽略轻量刷新失败 */ }
    },
    resumeSavedSession: async () => {
      const { apiConnected, gameStatus, engineStatus, preferences, agentFeed, dryRunMode, targetMatches, pendingAction } = get();
      if (pendingAction || engineStatus.state !== "idle") return;
      if (!apiConnected) return toast("正在连接本地后端服务，请稍候");
      if (!gameStatus.detected) return toast("请先启动《崩坏：星穹铁道》");
      if (agentFeed.takeover === true || !engineStatus.can_start) {
        return toast(engineStatus.block_reason || "Agent 正在接管操控，请先释放接管");
      }
      if (!dryRunMode && !gameStatus.is_admin) {
        return toast("当前未以管理员身份运行，实机模式无法模拟键鼠（请以管理员重启或切换为演练模式）");
      }
      set({ pendingAction: "resumeSavedSession" });
      try {
        set({ engineStatus: await apiClient.startEngine(dryRunMode, targetMatches, true) });
        toast("已加载最近对局进度并继续自动对局");
        if (preferences.auto_show_hud && !hudUserHidden) applyHudResult(await setHudVisible(true));
      } catch (e) { toastError(e, "从存档继续失败"); }
      finally { set({ pendingAction: null }); }
    },
    deleteSavedSession: async () => {
      if (get().pendingAction) return;
      set({ pendingAction: "deleteSavedSession" });
      try {
        await apiClient.deleteSavedSession();
        set({ savedSession: { exists: false } });
        toast("已删除最近一局存档");
      } catch (e) { toastError(e, "删除存档失败"); }
      finally { set({ pendingAction: null }); }
    },
    captureOnce: async () => {
      if (get().pendingAction) return;
      if (!get().apiConnected) return toast("正在连接本地后端服务，请稍候");
      if (!get().gameStatus.detected) return toast("请先启动《崩坏：星穹铁道》");
      set({ pendingAction: "captureOnce" });
      try { await apiClient.captureOnce(); usePreviewStore.getState().bump(); toast("截图识别完成"); } catch (e) { toastError(e, "截图识别失败"); }
      finally { set({ pendingAction: null }); }
    },
    toggleHud: async () => {
      const wantVisible = !get().hudVisible;
      try {
        const res = await setHudVisible(wantVisible);
        applyHudResult(res);
        if (wantVisible) {
          if (res.visible) {
            hudUserHidden = false;
            toast("已开启游戏右上角悬浮窗");
          } else if (!res.reason) {
            toast("未能开启游戏悬浮窗");
          }
        } else {
          if (!res.visible) {
            hudUserHidden = true;
            if (!res.reason) toast("已隐藏游戏悬浮窗");
          } else {
            toast(res.reason || "未能隐藏游戏悬浮窗");
          }
        }
      } catch (e) {
        toastError(e, "切换悬浮窗失败");
      }
    },
    releaseAgentTakeover: async () => {
      try {
        await apiClient.releaseAgentTakeover("desktop_ui");
        const [engineStatus, agentFeed] = await Promise.all([apiClient.getEngineStatus(), apiClient.getAgentFeed()]);
        set({ engineStatus, agentFeed }); toast("已释放 Agent 接管，可重新启动自动对局");
      } catch (e) { toastError(e, "释放 Agent 接管失败"); }
    },
    setTheme: (theme) => get().updatePreferences({ theme }),
    updatePreferences: async (patch) => {
      const prevPrefs = get().preferences, prevHudVisible = get().hudVisible;
      const hudTouched = typeof patch.auto_show_hud === "boolean";
      if (patch.theme) applyThemeAttr(patch.theme);
      if (hudTouched) {
        const nextVisible = patch.auto_show_hud as boolean;
        if (nextVisible) hudUserHidden = false;
        set({ hudVisible: nextVisible });
        requestHud(nextVisible);
      }
      set((s) => ({ preferences: { ...s.preferences, ...patch } }));
      try {
        set({ preferences: await apiClient.updatePreferences(patch) });
      } catch (e) {
        applyThemeAttr(prevPrefs.theme);
        const rollback: Partial<AppState> = { preferences: prevPrefs };
        if (hudTouched) {
          rollback.hudVisible = prevHudVisible;
          void setHudVisible(prevHudVisible).then((res) => set({ hudVisible: res.visible })).catch(() => {});
        }
        set(rollback);
        toastError(e, "设置保存失败，已还原");
      }
    },
    updateTools: async (patch) => {
      const prevTools = get().tools;
      set((s) => ({ tools: { ...s.tools, ...patch } }));
      try { set({ tools: await apiClient.updateToolSwitches(patch) }); }
      catch (e) { set({ tools: prevTools }); toastError(e, "道具开关保存失败，已还原"); }
    },
    refreshHotkeyStatuses: async () => {
      if (!isTauriEnv()) return;
      try { set({ hotkeyStatuses: await getHotkeyStatusesNative() }); } catch { /* 老内核没有 get_hotkey_statuses：保持空列表，UI 自行隐藏状态标记 */ }
    },
    updateHotkeys: async (patch) => {
      const prevHotkeys = get().preferences.hotkeys;
      const nextHotkeys = { ...prevHotkeys, ...patch };
      set((s) => ({ preferences: { ...s.preferences, hotkeys: nextHotkeys } }));
      try {
        const statuses = await updateHotkeysNative(nextHotkeys);
        const finalStatuses = statuses.length > 0 ? statuses : await getHotkeyStatusesNative().catch(() => [] as HotkeyStatus[]);
        set({ hotkeyStatuses: finalStatuses });
        lastSyncedHotkeysJson = JSON.stringify(nextHotkeys);
        let persistError: unknown = null;
        try {
          const savedPrefs = await apiClient.updatePreferences({ hotkeys: nextHotkeys });
          lastSyncedHotkeysJson = JSON.stringify(savedPrefs.hotkeys ?? nextHotkeys);
          set({ preferences: savedPrefs });
        } catch (err) {
          persistError = err;
        }
        const conflicts = finalStatuses.filter((h) => !h.registered);
        if (conflicts.length > 0 && persistError) {
          toast(`快捷键注册冲突且保存偏好失败：${conflicts.map((h) => h.accelerator || h.action).join("、")}`);
        } else if (conflicts.length > 0) {
          toast(`快捷键注册冲突：${conflicts.map((h) => h.accelerator || h.action).join("、")}`);
        } else if (persistError) {
          toastError(persistError, "快捷键已注册但保存偏好失败");
        } else {
          toast("已更新全局快捷键");
        }
      } catch (e) { set((s) => ({ preferences: { ...s.preferences, hotkeys: prevHotkeys } })); toastError(e, "更新快捷键失败"); }
    },
    toggleWishlistHero: async (heroName) => {
      const cat = get().seasonCatalog;
      if (!cat) return;
      if (wishlistBaseline === null) wishlistBaseline = cat.wishlist;
      const prevList = cat.wishlist;
      const nextList = prevList.includes(heroName) ? prevList.filter((h) => h !== heroName) : [...prevList, heroName];
      const reqId = ++wishlistSeq;
      set({ seasonCatalog: { ...cat, wishlist: nextList } });
      try {
        const res = await apiClient.updateWishlist(nextList);
        if (reqId !== wishlistSeq) return;
        wishlistBaseline = null;
        set((s) => (s.seasonCatalog ? { seasonCatalog: { ...s.seasonCatalog, wishlist: res.heroes } } : {}));
      } catch (e) {
        if (reqId !== wishlistSeq) return;
        const rollbackList = wishlistBaseline ?? prevList;
        wishlistBaseline = null;
        set((s) => (s.seasonCatalog ? { seasonCatalog: { ...s.seasonCatalog, wishlist: rollbackList } } : {}));
        toastError(e, "保存留牌失败，已还原");
      }
    },
    updateWeight: async (kind, title, value) => {
      const cat = get().seasonCatalog;
      if (!cat) return;
      const key = kind === "environment" ? "environments" : "strategies";
      const timerKey = `${kind}:${title}`;
      if (!committedWeights.has(timerKey)) {
        const curWeight = cat[key].find((item) => item.title === title)?.weight;
        if (curWeight !== undefined) committedWeights.set(timerKey, curWeight);
      }
      set((s) => (s.seasonCatalog ? {
        seasonCatalog: { ...s.seasonCatalog, [key]: s.seasonCatalog[key].map((item) => (item.title === title ? { ...item, weight: value } : item)) },
      } : {}));
      // 220ms 滑块防抖写盘，配合按 key 递增序号杜绝并发请求乱序覆盖
      const prevTimer = pendingWeightTimers.get(timerKey);
      if (prevTimer !== undefined) window.clearTimeout(prevTimer);
      pendingWeightTimers.set(timerKey, window.setTimeout(() => {
        pendingWeightTimers.delete(timerKey);
        const seq = (weightRequestSeq.get(timerKey) ?? 0) + 1;
        weightRequestSeq.set(timerKey, seq);
        void apiClient
          .updateWeights(kind, { [title]: value })
          .then((res) => {
            if (weightRequestSeq.get(timerKey) !== seq) return;
            committedWeights.delete(timerKey);
            const updated = res.items.find((item) => item.title === title);
            if (!updated) return;
            set((s) => (s.seasonCatalog ? {
              seasonCatalog: { ...s.seasonCatalog, [key]: s.seasonCatalog[key].map((item) => (item.title === title ? updated : item)) },
            } : {}));
          })
          .catch((e) => {
            if (weightRequestSeq.get(timerKey) !== seq) return;
            const committed = committedWeights.get(timerKey);
            committedWeights.delete(timerKey);
            if (committed !== undefined) {
              set((s) => (s.seasonCatalog ? {
                seasonCatalog: { ...s.seasonCatalog, [key]: s.seasonCatalog[key].map((item) => (item.title === title ? { ...item, weight: committed } : item)) },
              } : {}));
            }
            toastError(e, "保存权重失败，已还原");
          });
      }, 220));
    },
  };
});
