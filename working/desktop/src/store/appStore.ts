import { create } from "zustand";
import { apiClient } from "../services/apiClient";
import {
  focusMainWindow,
  listenHudVisibility,
  setHudVisible,
  toggleHudWindow,
} from "../services/tauriBridge";
import { EventStreamClient } from "../services/wsClient";
import type {
  EngineStatus,
  ExtensionModuleInfo,
  GameProcessStatus,
  LogEntry,
  MatchState,
  SeasonCatalog,
  ThemeMode,
  ToolSwitches,
  UserPreferences,
} from "../types/api";
import { formatError } from "../utils/format";

const INITIAL_GAME: GameProcessStatus = {
  detected: false,
  process_running: false,
  window_found: false,
  window_minimized: false,
  is_foreground: false,
  is_admin: true,
  pid: null,
  hwnd: null,
  window_title: null,
  width: 0,
  height: 0,
  client_x: 0,
  client_y: 0,
  win_x: 0,
  win_y: 0,
  win_width: 0,
  win_height: 0,
  message: "正在检测《崩坏：星穹铁道》...",
  checked_at: 0,
};

const INITIAL_ENGINE: EngineStatus = {
  state: "idle",
  text: "待机",
  dry_run: false,
  can_start: false,
  block_reason: "未检测到《崩坏：星穹铁道》",
};

const INITIAL_MATCH: MatchState = {
  stage: "",
  phase: "",
  round: 0,
  gold: 0,
  interest: 0,
  hp: 100,
  streak: 0,
  level: 0,
  board_count: 0,
  board_cap: 0,
  bench_count: 0,
  bench_cap: 9,
  partner: "",
  partner_name: "",
  match_bosses: [null, null, null],
  current_boss: "",
  action_hint: "",
  field_units: [],
  bench_units: [],
  active_bonds: [],
  shop_slots: [],
  shop_highlights: {},
  gold_history: [],
  updated_at: 0,
};

const INITIAL_PREFS: UserPreferences = {
  theme: "dark",
  auto_show_hud: true,
  hud_shop_highlight: true,
  minimize_to_tray: false,
  hotkeys: {
    toggle_run: "F7",
    capture: "F8",
    toggle_hud: "F9",
    emergency_abort: "Shift+Escape",
  },
};

const INITIAL_TOOLS: ToolSwitches = {
  enable_wrench_guard: true,
  enable_furnace_reforge: true,
};

let wsClient: EventStreamClient | null = null;
let hydrateInFlight: Promise<boolean> | null = null;
let fallbackPollTimer: number | null = null;
let hudListenerAttached = false;
let toastTimer: number | null = null;
const pendingWeightTimers = new Map<string, number>();

export interface AppState {
  apiConnected: boolean;
  activeTab: string;
  logDrawerOpen: boolean;
  cmdPaletteOpen: boolean;
  hudVisible: boolean;
  previewTs: number;
  toast: string | null;

  gameStatus: GameProcessStatus;
  engineStatus: EngineStatus;
  matchState: MatchState;
  seasonCatalog: SeasonCatalog | null;
  preferences: UserPreferences;
  tools: ToolSwitches;
  logs: LogEntry[];
  extensions: ExtensionModuleInfo[];

  bootstrap: () => Promise<void>;
  setActiveTab: (tab: string) => void;
  setLogDrawerOpen: (open: boolean) => void;
  setCmdPaletteOpen: (open: boolean) => void;
  showToast: (msg: string) => void;

  recheckGame: () => Promise<void>;
  toggleRun: () => Promise<void>;
  stopRun: () => Promise<void>;
  emergencyAbort: () => Promise<void>;
  captureOnce: () => Promise<void>;
  toggleHud: () => Promise<void>;

  setTheme: (theme: ThemeMode) => Promise<void>;
  updatePreferences: (patch: Partial<UserPreferences>) => Promise<void>;
  updateTools: (patch: Partial<ToolSwitches>) => Promise<void>;
  toggleWishlistHero: (heroName: string) => Promise<void>;
  updateWeight: (kind: "environment" | "strategy", title: string, value: number) => Promise<void>;
}

function applyThemeAttr(theme: ThemeMode): void {
  document.documentElement.setAttribute("data-theme", theme);
}

export const useAppStore = create<AppState>((set, get) => {
  const hydrateAll = async (): Promise<boolean> => {
    if (hydrateInFlight) return hydrateInFlight;
    hydrateInFlight = (async () => {
      try {
        const [gameStatus, engineStatus, matchState, catalog, prefs, tools, logsResp, extResp] =
          await Promise.all([
            apiClient.getGameStatus(true),
            apiClient.getEngineStatus(),
            apiClient.getMatchState(),
            apiClient.getSeasonCatalog(),
            apiClient.getPreferences(),
            apiClient.getToolSwitches(),
            apiClient.getLogs(80),
            apiClient.getExtensions(),
          ]);
        applyThemeAttr(prefs.theme);
        void setHudVisible(prefs.auto_show_hud).catch(() => {});
        set({
          apiConnected: true,
          gameStatus,
          engineStatus,
          matchState,
          seasonCatalog: catalog,
          preferences: prefs,
          tools,
          logs: logsResp.logs,
          extensions: extResp.extensions,
        });
        return true;
      } catch {
        if (!wsClient?.isConnected()) {
          set({ apiConnected: false });
        }
        return false;
      } finally {
        hydrateInFlight = null;
      }
    })();
    return hydrateInFlight;
  };

  /** 当 WebSocket 尚未建立或被代理阻断时，自动启用轻量 HTTP/IPC 轮询兜底，WS 恢复后自动停用 */
  const ensureFallbackPoll = () => {
    if (fallbackPollTimer !== null) return;
    fallbackPollTimer = window.setInterval(() => {
      if (wsClient?.isConnected()) {
        if (fallbackPollTimer !== null) {
          window.clearInterval(fallbackPollTimer);
          fallbackPollTimer = null;
        }
        return;
      }
      if (!get().seasonCatalog) {
        void hydrateAll();
        return;
      }
      void Promise.all([
        apiClient.getGameStatus(false),
        apiClient.getEngineStatus(),
        apiClient.getMatchState(),
      ])
        .then(([gameStatus, engineStatus, matchState]) => {
          set({ apiConnected: true, gameStatus, engineStatus, matchState });
        })
        .catch(() => {
          if (!wsClient?.isConnected()) {
            set({ apiConnected: false });
          }
        });
    }, 1500);
  };

  return {
    apiConnected: false,
    activeTab: "home",
    logDrawerOpen: false,
    cmdPaletteOpen: false,
    hudVisible: false,
    previewTs: 0,
    toast: null,

    gameStatus: INITIAL_GAME,
    engineStatus: INITIAL_ENGINE,
    matchState: INITIAL_MATCH,
    seasonCatalog: null,
    preferences: INITIAL_PREFS,
    tools: INITIAL_TOOLS,
    logs: [],
    extensions: [],

    showToast: (msg) => {
      if (toastTimer !== null) {
        window.clearTimeout(toastTimer);
      }
      set({ toast: msg });
      toastTimer = window.setTimeout(() => {
        toastTimer = null;
        if (get().toast === msg) set({ toast: null });
      }, 3200);
    },

    setActiveTab: (tab) => set({ activeTab: tab }),
    setLogDrawerOpen: (open) => set({ logDrawerOpen: open }),
    setCmdPaletteOpen: (open) => set({ cmdPaletteOpen: open }),

    bootstrap: async () => {
      applyThemeAttr(get().preferences.theme);

      if (!hudListenerAttached) {
        hudListenerAttached = true;
        void listenHudVisibility((visible) => {
          set({ hudVisible: visible });
        }).catch(() => {});
      }

      if (!wsClient) {
        wsClient = new EventStreamClient(apiClient.wsUrl());
        wsClient.onConnectionChange((connected) => {
          if (connected) {
            if (fallbackPollTimer !== null) {
              window.clearInterval(fallbackPollTimer);
              fallbackPollTimer = null;
            }
            set({ apiConnected: true });
            void hydrateAll();
          } else {
            // WS 断开时不立即判死，转入 HTTP/IPC 轮询兜底
            ensureFallbackPoll();
          }
        });
        wsClient.onEvent((env) => {
          if (env.topic === "bootstrap") {
            const data = env.data as {
              game_status: GameProcessStatus;
              engine_status: EngineStatus;
              match_state: MatchState;
              preferences: UserPreferences;
              tools: ToolSwitches;
              logs: LogEntry[];
            };
            applyThemeAttr(data.preferences.theme);
            void setHudVisible(data.preferences.auto_show_hud).catch(() => {});
            set({
              apiConnected: true,
              gameStatus: data.game_status,
              engineStatus: data.engine_status,
              matchState: data.match_state,
              preferences: data.preferences,
              tools: data.tools,
              logs: data.logs || [],
            });
            if (!get().seasonCatalog) {
              void Promise.all([apiClient.getSeasonCatalog(), apiClient.getExtensions()])
                .then(([catalog, extResp]) => {
                  set({ seasonCatalog: catalog, extensions: extResp.extensions });
                })
                .catch(() => {});
            }
          } else if (env.topic === "game.status") {
            set({ apiConnected: true, gameStatus: env.data as GameProcessStatus });
          } else if (env.topic === "engine.status") {
            set({ apiConnected: true, engineStatus: env.data as EngineStatus });
          } else if (env.topic === "engine.state") {
            set({ apiConnected: true, matchState: env.data as MatchState });
          } else if (env.topic === "engine.log") {
            const entry = env.data as LogEntry;
            set((s) => ({ logs: [entry, ...s.logs].slice(0, 300) }));
          } else if (env.topic === "engine.frame") {
            const ts = (env.data as { ts?: number })?.ts || Date.now();
            set({ previewTs: ts });
          } else if (env.topic === "preferences.updated") {
            const prefs = env.data as UserPreferences;
            applyThemeAttr(prefs.theme);
            set({ preferences: prefs });
          } else if (env.topic === "tools.updated") {
            set({ tools: env.data as ToolSwitches });
          } else if (env.topic === "ui.focus_main") {
            void focusMainWindow().catch(() => {});
          }
        });
        wsClient.connect();
      }

      const ok = await hydrateAll();
      if (!ok || !wsClient.isConnected()) {
        ensureFallbackPoll();
      }
    },

    recheckGame: async () => {
      try {
        if (!wsClient?.isConnected()) {
          wsClient?.reconnectNow();
        }
        const [status, eng] = await Promise.all([
          apiClient.recheckGameStatus(),
          apiClient.getEngineStatus(),
        ]);
        set({ apiConnected: true, gameStatus: status, engineStatus: eng });
        if (!get().seasonCatalog) {
          void hydrateAll();
        }
        get().showToast(status.detected ? status.message : "仍未检测到《崩坏：星穹铁道》");
      } catch (e) {
        set({ apiConnected: false });
        wsClient?.reconnectNow();
        ensureFallbackPoll();
        get().showToast(formatError(e, "检测失败，正在重连本地服务..."));
      }
    },

    toggleRun: async () => {
      const { gameStatus, engineStatus, preferences } = get();
      if (!gameStatus.detected) {
        get().showToast("请先启动《崩坏：星穹铁道》");
        return;
      }
      try {
        if (engineStatus.state === "running") {
          const next = await apiClient.pauseEngine();
          set({ engineStatus: next });
        } else if (engineStatus.state === "paused") {
          const next = await apiClient.resumeEngine();
          set({ engineStatus: next });
        } else {
          const next = await apiClient.startEngine(false);
          set({ engineStatus: next });
          if (preferences.auto_show_hud) {
            const vis = await setHudVisible(true);
            set({ hudVisible: vis });
          }
        }
      } catch (e) {
        get().showToast(formatError(e, "操作失败"));
      }
    },

    stopRun: async () => {
      try {
        const next = await apiClient.stopEngine();
        set({ engineStatus: next });
        get().showToast("已停止自动对局");
      } catch (e) {
        get().showToast(formatError(e, "停止失败"));
      }
    },

    emergencyAbort: async () => {
      try {
        const next = await apiClient.abortEngine();
        set({ engineStatus: next });
        get().showToast("已执行紧急停止");
      } catch (e) {
        get().showToast(formatError(e, "紧急停止失败"));
      }
    },

    captureOnce: async () => {
      if (!get().gameStatus.detected) {
        get().showToast("请先启动《崩坏：星穹铁道》");
        return;
      }
      try {
        await apiClient.captureOnce();
        set({ previewTs: Date.now() });
        get().showToast("截图识别完成");
      } catch (e) {
        get().showToast(formatError(e, "截图识别失败"));
      }
    },

    toggleHud: async () => {
      const next = await toggleHudWindow();
      set({ hudVisible: next });
      get().showToast(next ? "已开启游戏右上角悬浮窗" : "已隐藏游戏悬浮窗");
    },

    setTheme: async (theme) => {
      applyThemeAttr(theme);
      set((s) => ({ preferences: { ...s.preferences, theme } }));
      try {
        const saved = await apiClient.updatePreferences({ theme });
        set({ preferences: saved });
      } catch {
        // keep local theme when offline
      }
    },

    updatePreferences: async (patch) => {
      if (patch.theme) applyThemeAttr(patch.theme);
      if (typeof patch.auto_show_hud === "boolean") {
        void setHudVisible(patch.auto_show_hud).catch(() => {});
        set({ hudVisible: patch.auto_show_hud });
      }
      set((s) => ({ preferences: { ...s.preferences, ...patch } }));
      try {
        const saved = await apiClient.updatePreferences(patch);
        set({ preferences: saved });
      } catch {
        // ignore offline
      }
    },

    updateTools: async (patch) => {
      set((s) => ({ tools: { ...s.tools, ...patch } }));
      try {
        const saved = await apiClient.updateToolSwitches(patch);
        set({ tools: saved });
      } catch {
        // ignore offline
      }
    },

    toggleWishlistHero: async (heroName) => {
      const cat = get().seasonCatalog;
      if (!cat) return;
      const exists = cat.wishlist.includes(heroName);
      const nextList = exists
        ? cat.wishlist.filter((h) => h !== heroName)
        : [...cat.wishlist, heroName];
      set({ seasonCatalog: { ...cat, wishlist: nextList } });
      try {
        const res = await apiClient.updateWishlist(nextList);
        set((s) =>
          s.seasonCatalog ? { seasonCatalog: { ...s.seasonCatalog, wishlist: res.heroes } } : {},
        );
      } catch (e) {
        get().showToast(formatError(e, "保存留牌失败"));
      }
    },

    updateWeight: async (kind, title, value) => {
      const cat = get().seasonCatalog;
      if (!cat) return;
      const key = kind === "environment" ? "environments" : "strategies";
      const updatedList = cat[key].map((item) =>
        item.title === title ? { ...item, weight: value } : item,
      );
      set({ seasonCatalog: { ...cat, [key]: updatedList } });

      // 220ms 滑块防抖写盘，杜绝高频拖拽造成并发请求乱序覆盖
      const timerKey = `${kind}:${title}`;
      const prevTimer = pendingWeightTimers.get(timerKey);
      if (prevTimer !== undefined) {
        window.clearTimeout(prevTimer);
      }
      const nextTimer = window.setTimeout(() => {
        pendingWeightTimers.delete(timerKey);
        void apiClient
          .updateWeights(kind, { [title]: value })
          .then((res) => {
            set((s) =>
              s.seasonCatalog ? { seasonCatalog: { ...s.seasonCatalog, [key]: res.items } } : {},
            );
          })
          .catch((e) => {
            get().showToast(formatError(e, "保存权重失败"));
          });
      }, 220);
      pendingWeightTimers.set(timerKey, nextTimer);
    },
  };
});
