import { create } from "zustand";
import { apiClient, ApiError } from "../services/apiClient";
import { EventStreamClient } from "../services/wsClient";
import { setHudVisible, toggleHudWindow } from "../services/tauriBridge";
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

const INITIAL_GAME: GameProcessStatus = {
  detected: false,
  process_running: false,
  window_found: false,
  window_minimized: false,
  pid: null,
  hwnd: null,
  window_title: null,
  width: 0,
  height: 0,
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
  minimize_to_tray: true,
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

interface AppState {
  apiConnected: boolean;
  activeTab: string;
  logDrawerOpen: boolean;
  cmdPaletteOpen: boolean;
  hudVisible: boolean;
  hudPreviewModalOpen: boolean;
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
  setHudPreviewModalOpen: (open: boolean) => void;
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

export const useAppStore = create<AppState>((set, get) => ({
  apiConnected: false,
  activeTab: "home",
  logDrawerOpen: false,
  cmdPaletteOpen: false,
  hudVisible: false,
  hudPreviewModalOpen: false,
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
    set({ toast: msg });
    window.setTimeout(() => {
      if (get().toast === msg) set({ toast: null });
    }, 3200);
  },

  setActiveTab: (tab) => set({ activeTab: tab }),
  setLogDrawerOpen: (open) => set({ logDrawerOpen: open }),
  setCmdPaletteOpen: (open) => set({ cmdPaletteOpen: open }),
  setHudPreviewModalOpen: (open) => set({ hudPreviewModalOpen: open }),

  bootstrap: async () => {
    applyThemeAttr(get().preferences.theme);

    if (!wsClient) {
      wsClient = new EventStreamClient(apiClient.wsUrl());
      wsClient.onConnectionChange((connected) => set({ apiConnected: connected }));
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
          set({
            gameStatus: data.game_status,
            engineStatus: data.engine_status,
            matchState: data.match_state,
            preferences: data.preferences,
            tools: data.tools,
            logs: data.logs || [],
          });
        } else if (env.topic === "game.status") {
          set({ gameStatus: env.data as GameProcessStatus });
        } else if (env.topic === "engine.status") {
          set({ engineStatus: env.data as EngineStatus });
        } else if (env.topic === "engine.state") {
          set({ matchState: env.data as MatchState });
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
        }
      });
      wsClient.connect();
    }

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
    } catch {
      set({ apiConnected: false });
    }
  },

  recheckGame: async () => {
    try {
      const status = await apiClient.recheckGameStatus();
      const eng = await apiClient.getEngineStatus();
      set({ gameStatus: status, engineStatus: eng });
      get().showToast(status.detected ? status.message : "仍未检测到《崩坏：星穹铁道》");
    } catch (e) {
      get().showToast(e instanceof Error ? e.message : "检测失败，请确认后端服务已启动");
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
      get().showToast(e instanceof ApiError ? e.message : "操作失败");
    }
  },

  stopRun: async () => {
    try {
      const next = await apiClient.stopEngine();
      set({ engineStatus: next });
    } catch (e) {
      get().showToast(e instanceof Error ? e.message : "停止失败");
    }
  },

  emergencyAbort: async () => {
    try {
      const next = await apiClient.abortEngine();
      set({ engineStatus: next });
      get().showToast("已执行紧急停止");
    } catch (e) {
      get().showToast(e instanceof Error ? e.message : "紧急停止失败");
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
      get().showToast(e instanceof Error ? e.message : "截图识别失败");
    }
  },

  toggleHud: async () => {
    const next = await toggleHudWindow();
    set({ hudVisible: next });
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
      get().showToast(e instanceof Error ? e.message : "保存留牌失败");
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
    try {
      const res = await apiClient.updateWeights(kind, { [title]: value });
      set((s) =>
        s.seasonCatalog ? { seasonCatalog: { ...s.seasonCatalog, [key]: res.items } } : {},
      );
    } catch (e) {
      get().showToast(e instanceof Error ? e.message : "保存权重失败");
    }
  },
}));
