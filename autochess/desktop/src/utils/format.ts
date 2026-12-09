export function formatActionHint(raw?: string | null): string {
  const text = (raw || "").trim();
  if (!text) return "";
  if (text === "UnifiedPolicyV3 detected btn_battle in action; waiting") return "策略 v3.2：检测到战斗进行中，等待结算";
  if (text === "UnifiedPolicyV3 clicked protagonist select entry; keeping round unchanged") return "策略 v3.2：已点击主角选择入口，等待选择界面";
  if (text.startsWith("UnifiedPolicyV3 deferred ")) return "策略 v3.2：交由基础状态机处理当前界面";
  const stateMap: Record<string, string> = {
    combat: "备战 / 战斗阶段识别中",
    shop: "商店界面决策中",
    lobby: "大厅界面待机中",
    unknown: "观察当前画面中",
    waiting_foreground: "游戏窗口未置顶，暂停等待切回",
    protagonist: "主角选择界面决策中",
  };
  if (stateMap[text.toLowerCase()]) return stateMap[text.toLowerCase()];
  const m = text.match(/^UnifiedPolicyV3\s+(?:executed|live)\s+(\S+)(?:.*?conf=([0-9.]+))?/);
  if (!m) return text;
  const code = m[1];
  const conf = m[2] ? `（置信度 ${(Number(m[2]) * 100).toFixed(0)}%）` : "";
  const oneIdx = (s: string) => (Number.isFinite(Number(s)) ? Number(s) + 1 : 1);
  if (code.startsWith("v3_buy_slot:")) return `策略 v3.2：购买商店第 ${oneIdx(code.slice(12))} 槽${conf}`;
  if (code.startsWith("v3_buy:")) return `策略 v3.2：购买商店第 ${oneIdx(code.slice(7))} 槽${conf}`;
  if (code.startsWith("v3_deploy:")) return `策略 v3.2：从备战席第 ${oneIdx(code.slice(10))} 格上场${conf}`;
  if (code.startsWith("v3_retract:")) return `策略 v3.2：将场上第 ${oneIdx(code.slice(11))} 位撤回备战席${conf}`;
  if (code.startsWith("v3_swap_zone:")) return `策略 v3.2：切换场上第 ${oneIdx(code.slice(13))} 位前/后排站位${conf}`;
  if (code.startsWith("v3_sell_field:")) return `策略 v3.2：出售场上第 ${oneIdx(code.slice(14))} 位角色${conf}`;
  if (code.startsWith("v3_sell_bench:")) return `策略 v3.2：出售备战席第 ${oneIdx(code.slice(14))} 格角色${conf}`;
  if (code.startsWith("v3_equip:")) {
    const [b, u] = code.slice(9).split("->");
    if (b !== undefined && u !== undefined) return `策略 v3.2：为场上第 ${oneIdx(u)} 位穿戴背包第 ${oneIdx(b)} 件装备${conf}`;
    return `策略 v3.2：穿戴背包装备${conf}`;
  }
  if (code.startsWith("v3_wrench_detach:")) return `策略 v3.2：使用拆装扳手卸下场上第 ${oneIdx(code.slice(17))} 位装备${conf}`;
  if (code.startsWith("v3_modal_pick:")) return `策略 v3.2：选择弹窗第 ${oneIdx(code.slice(14))} 张卡片${conf}`;
  const simple: Record<string, string> = {
    v3_modal_refresh: "策略 v3.2：刷新弹窗选项",
    v3_confirm_advance: "策略 v3.2：确认并进入下一阶段",
    v3_buy_exp: "策略 v3.2：购买经验升级",
    v3_refresh_shop: "策略 v3.2：刷新商店",
    v3_toggle_shop_lock: "策略 v3.2：切换商店锁定状态",
    v3_shop_open: "策略 v3.2：点击金币展开商店",
    v3_shop_close: "策略 v3.2：收起商店返回备战",
    v3_end_prep: "策略 v3.2：准备完毕，点击出战",
    v3_battle: "策略 v3.2：准备完毕，点击出战",
    v3_pass: "策略 v3.2：本步待机观察",
  };
  return simple[code] ? `${simple[code]}${conf}` : `策略 v3.2：执行对局操作${conf}`;
}
export function formatError(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message) return err.message;
  return typeof err === "string" && err.trim() ? err.trim() : fallback;
}
export function formatSeasonName(raw?: string | null): string {
  if (!raw || !raw.trim()) return "S2 入画奇航";
  return raw.replace(/_/g, " ");
}
const COST_BORDER: Record<number, string> = { 1: "#8a94a6", 2: "#52be8c", 3: "#68aee0", 4: "#a98be8", 5: "#d8b36c" };
export function costBorderColor(cost: number): string { return cost >= 5 ? COST_BORDER[5] : COST_BORDER[cost] ?? COST_BORDER[1]; }
export function formatDecodedLineup(data: unknown): string {
  if (!data || typeof data !== "object") return String(data ?? "");
  const obj = data as Record<string, unknown>;
  const parts: string[] = [];
  if (typeof obj.name === "string" && obj.name) parts.push(`阵容：${obj.name}`);
  if (typeof obj.carry === "string" && obj.carry) parts.push(`主C：${obj.carry}`);
  if (Array.isArray(obj.core_bonds) && obj.core_bonds.length > 0) parts.push(`羁绊：${obj.core_bonds.join(" / ")}`);
  if (Array.isArray(obj.heroes) && obj.heroes.length > 0) parts.push(`角色：${obj.heroes.join("、")}`);
  if (obj.formation && typeof obj.formation === "object") {
    const fm = obj.formation as Record<string, unknown>;
    const merged = [...(Array.isArray(fm.front) ? fm.front.filter(Boolean) : []), ...(Array.isArray(fm.back) ? fm.back.filter(Boolean) : [])];
    if (merged.length > 0) parts.push(`编队：${merged.join("、")}`);
  }
  return parts.length > 0 ? parts.join(" ｜ ") : JSON.stringify(data);
}
