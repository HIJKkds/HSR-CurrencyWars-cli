export type ThemeMode = "dark" | "light";
export interface GameProcessStatus {
  detected: boolean; process_running: boolean; window_found: boolean; window_minimized: boolean; is_foreground: boolean; is_admin: boolean;
  pid: number | null; hwnd: number | null; window_title: string | null; width: number; height: number; client_x: number; client_y: number;
  win_x: number; win_y: number; win_width: number; win_height: number; message: string; checked_at: number;
}
/** 引擎运行态：starting/stopping 为启停过渡态，UI 必须禁用相关按钮并渲染过渡文案（与后端 EngineStatus Literal 对齐） */
export type EngineState = "idle" | "starting" | "running" | "stopping" | "paused" | "aborted" | "error";
export interface EngineStatus { state: EngineState; text: string; dry_run: boolean; can_start: boolean; block_reason: string | null; target_matches?: number; matches_started?: number; quota_reached?: boolean }
export interface SavedSessionUnit { role_name: string; star: number; items: string[] }
export interface SavedMatchSession {
  exists: boolean;
  match_id?: string;
  status?: string;
  stage?: string;
  round_num?: number;
  hp?: number | null;
  gold?: number | null;
  current_pop?: number | null;
  max_pop?: number | null;
  main_bond?: string;
  secondary_bonds?: string[];
  locked_primary_carry?: string;
  field_roles?: SavedSessionUnit[];
  environments?: string[];
  strategies?: string[];
  updated_at?: number;
}
export interface RosterUnit { id: string; name: string; cost: number; costs: number[]; star: number; star_label: string; zone: "board" | "bench"; position: string; items: string[] }
export interface ActiveBondItem { id: string; name: string; count: number; active_tier: number; next_tier: number; thresholds: number[]; is_single: boolean }
export interface MatchState {
  stage: string; phase: string; round: number; gold: number; interest: number; hp: number; streak: number; level: number;
  board_count: number; board_cap: number; bench_count: number; bench_cap: number; partner: string; partner_name: string;
  match_bosses: Array<string | null>; current_boss: string; enemy_affixes: string[]; action_hint: string; field_units: RosterUnit[]; bench_units: RosterUnit[];
  active_bonds: ActiveBondItem[]; shop_slots: string[]; shop_highlights: Record<string, string>; gold_history: Array<{ stage: string; gold: number }>; updated_at: number;
}
export interface LogEntry { id: number; timestamp: string; level: "info" | "success" | "warning" | "error"; message: string }
export interface SeasonCharacter { id: string; name: string; cost: number; costs: number[]; position: string; multi_bonds: string[]; single_bond: string | null; recommended_items: string[]; tags: string[] }
export interface SeasonBond { id: string; name: string; thresholds: number[]; is_single: boolean }
export interface WeightItem { title: string; tier: string; weight: number; rarity: string; category: string; description: string }
export interface SeasonCatalog {
  season_id: string; season_name: string; version: string; characters: SeasonCharacter[]; bonds: SeasonBond[]; high_cost_characters: SeasonCharacter[];
  wishlist: string[]; environments: WeightItem[]; strategies: WeightItem[];
}
export interface ToolSwitches { enable_wrench_guard: boolean; enable_furnace_reforge: boolean }
export interface UserPreferences { theme: ThemeMode; auto_show_hud: boolean; hud_shop_highlight: boolean; exit_with_game: boolean; hotkeys: Record<string, string> }
export interface HotkeyStatus { action: string; accelerator: string; registered: boolean; error?: string }
export type BackendLifecycle = "starting" | "ready" | "failed" | "idle";
export interface BackendState { state: BackendLifecycle; reason?: string; log_path?: string }
export interface ReportExportResult { ok?: boolean; reason?: string; html_path: string; json_path: string; exists: boolean }
export interface ExtensionModuleInfo { id: string; name: string; prefix: string; version: string; description: string }
export interface LineupModelValMetrics { top1_hit?: number; top3_hit?: number; ndcg3?: number; mrr?: number; trap_avoid_rate?: number }
export interface ActiveGuideSummary {
  main_bond?: string; support_bond?: string; support_bonds?: string[]; confidence?: number; main_vote?: number; bond_votes?: Record<string, number>;
  guide_id?: string; guide_title?: string; stage_plane?: number; stage_roles?: string[]; final_roles?: string[]; carry_roles?: string[];
  protagonist_halos?: string[]; preferred_strategies?: string[];
}
export interface BossCounterPlanSummary { match_bosses: string[]; active_count: number; need_healer: boolean; need_cleanse: boolean; counter_bonds: string[]; avoid_bonds: string[]; alerts: string[] }
/** 攻略阵容锁定快照（后端 LineupCommitmentState.to_dict() + policy_engine 附加字段） */
export interface LineupCommitment {
  locked_guide_id?: string; locked_guide_title?: string; locked_main_bond?: string; locked_primary_carry?: string;
  sibling_guide_ids?: string[]; target_core_roles?: string[]; stage_roles?: string[]; core_lineup_roles?: string[];
  lock_plane?: number; lock_score?: number; pivot_candidate_id?: string; pivot_streak?: number;
  pivot_last_key?: string; switch_count?: number; last_pivot_reason?: string; opening_signal_consumed?: boolean;
  inertia_bonus?: Record<string, number>; main_bond?: string;
}
export interface UnifiedPolicyV3Summary {
  available: boolean; version?: string; param_count?: number; final_train_pool?: number;
  val_top1?: number; val_top3?: number; a8_20_clear_rate?: number; a8_50_clear_rate?: number; onnx_size_mb?: number;
}
export interface LineupModelStatus {
  available: boolean; guides_count: number; model_type: string; exported_at: string; val_metrics: LineupModelValMetrics;
  unified_v3?: UnifiedPolicyV3Summary;
  main_bond: string; support_bond: string; support_bonds: string[]; active_guide_summary: ActiveGuideSummary; boss_counter_plan: BossCounterPlanSummary;
  lineup_commitment: LineupCommitment;
}
export interface WsEnvelope<T = unknown> { topic: string; ts?: number; data: T }
/* Agent 悬浮窗推流（GET /api/v1/agent/overlay/feed、WS topic "agent.feed"）：字段全部可选、向下兼容 */
export interface AgentFeedEntry {
  seq: number; ts: number; time_str: string; kind: "thought" | "action" | "info" | string;
  thinking?: string; next_plan?: string; output?: string; action?: string; ok?: boolean; dry_run?: boolean; repeat_count?: number;
}
/** Agent 悬浮窗 HUD 字段（与 core/agent_bridge/overlay_feed.py 的 _HUD_KEYS 对齐：无 auto_combat） */
export interface AgentFeedHud {
  stage?: string; gold?: number | null; hp?: number | null; current_pop?: number | null; max_pop?: number | null;
  in_action?: boolean; modal_title?: string; state_id?: string; dry_run?: boolean; admin?: boolean;
}
export interface AgentFeedState {
  ok: boolean; seq: number; updated_at: number; takeover?: boolean; latest_thinking: string; latest_next_plan: string; latest_output: string;
  hud: AgentFeedHud; entries: AgentFeedEntry[];
}
