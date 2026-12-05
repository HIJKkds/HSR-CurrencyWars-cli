import { useEffect, useRef, useState, type ReactNode } from "react";
import { Download, Lock, RefreshCw, RotateCcw, Upload } from "lucide-react";
import { Button, Kbd, Panel, Segmented, Switch } from "../components/ui";
import { apiClient } from "../services/apiClient";
import { getAutoElevateStatus, isTauriEnv, relaunchAsAdmin, setAutoElevateEnabled, type AutoElevateStatus, type ElevationMode } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import type { HotkeyStatus, ThemeMode, UserPreferences } from "../types/api";
import { formatError } from "../utils/format";
import { EngineSection, type EngineRow } from "./settings/EngineSection";
const ROW_CLS = "grid grid-cols-[1fr_auto] items-center gap-3 py-2 border-t border-line first:border-t-0 first:pt-0 last:pb-0";
const Row = ({ title, desc, children, tone }: { title: ReactNode; desc?: ReactNode; children?: ReactNode; tone?: "danger" }) => (
  <div className={ROW_CLS}>
    <div className="min-w-0">
      <div className={`text-[12px] ${tone === "danger" ? "text-danger" : "text-fg"}`}>{title}</div>
      {desc !== undefined && <div className="mt-0.5 text-[11px] text-fg-3">{desc}</div>}
    </div>
    {children !== undefined && <div className="flex items-center gap-2 shrink-0">{children}</div>}
  </div>
);
const ReadonlyFlag = ({ text }: { text: string }) => (<span className="inline-flex items-center gap-1.5 text-[11px] text-fg-3"><Lock className="w-3 h-3 shrink-0" />{text}</span>);
const HotkeyBadge = ({ status }: { status?: HotkeyStatus }) => status ? (
  <span className={`text-[11px] ${status.registered ? "text-ok" : "text-danger"}`} title={status.error || (status.registered ? "已注册到系统" : "注册冲突")}>{status.registered ? "已注册" : "冲突"}</span>
) : null;
interface HotkeyRowDef { action: string; title: string; fallback: string; danger?: boolean }
const HOTKEY_ROWS: HotkeyRowDef[] = [
  { action: "toggle_run", title: "开始 / 暂停", fallback: "F7" }, { action: "capture", title: "单步截图识别", fallback: "F8" },
  { action: "toggle_hud", title: "显示 / 隐藏悬浮窗", fallback: "F9" }, { action: "emergency_abort", title: "紧急停止", fallback: "Shift + Esc", danger: true },
];
const ELEVATION_MODE_LABEL: Record<ElevationMode, string> = { scheduled_task: "计划任务提权", explicit_uac: "单次 UAC", already_elevated: "已提权运行", unsupported: "不支持自动提权" };
const normalizeHotkeyAction = (action: string): string => action.toLowerCase().replace(/[-:\s]/g, "_");
const CODE_KEY_MAP: Record<string, string> = {
  Space: "Space", Escape: "Escape", Enter: "Enter", NumpadEnter: "Enter", Tab: "Tab", Backspace: "Backspace",
  Delete: "Delete", Insert: "Insert", Home: "Home", End: "End", PageUp: "PageUp", PageDown: "PageDown",
  Minus: "-", Equal: "=", BracketLeft: "[", BracketRight: "]", Backslash: "\\", Semicolon: ";",
  Quote: "'", Comma: ",", Period: ".", Slash: "/", Backquote: "`",
};
function mapCodeToKeyName(e: KeyboardEvent): string {
  const code = e.code || "";
  if (/^Key([A-Z])$/.test(code)) return code.slice(3);
  if (/^Digit([0-9])$/.test(code)) return code.slice(5);
  if (/^F([1-9]|1[0-2])$/.test(code)) return code;
  if (/^Numpad([0-9])$/.test(code)) return code;
  if (code.startsWith("Arrow")) return code;
  if (CODE_KEY_MAP[code]) return CODE_KEY_MAP[code];
  return e.key === " " ? "Space" : e.key.length === 1 ? e.key.toUpperCase() : e.key;
}
function canToggleAutoElevate(st: AutoElevateStatus): boolean {
  if (st.elevation_mode === "explicit_uac" || st.elevation_mode === "unsupported") return false;
  if (st.elevation_mode === "already_elevated") {
    if (st.auto_elevate_enabled || st.task_registered) return true;
    const reason = st.elevation_reason || "";
    if (reason.includes("不注册") || reason.includes("禁止") || reason.includes("用户可写") || reason.includes("无法")) return false;
    return reason.includes("支持");
  }
  return true;
}
interface SwitchRowDef { key: string; title: string; desc: string; label: string; checked: boolean; patch: (next: boolean) => Partial<UserPreferences> }
const THEME_OPTIONS = [["dark", "深色"], ["light", "浅色"]] as const;
export function SettingsPage() {
  const preferences = useAppStore((s) => s.preferences);
  const setTheme = useAppStore((s) => s.setTheme);
  const updatePreferences = useAppStore((s) => s.updatePreferences);
  const engineStatus = useAppStore((s) => s.engineStatus);
  const gameStatus = useAppStore((s) => s.gameStatus);
  const recheckGame = useAppStore((s) => s.recheckGame);
  const extensions = useAppStore((s) => s.extensions);
  const showToast = useAppStore((s) => s.showToast);
  const bootstrap = useAppStore((s) => s.bootstrap);
  const backendState = useAppStore((s) => s.backendState);
  const hotkeyStatuses = useAppStore((s) => s.hotkeyStatuses);
  const refreshHotkeyStatuses = useAppStore((s) => s.refreshHotkeyStatuses);
  const updateHotkeys = useAppStore((s) => s.updateHotkeys);
  const dryRunMode = useAppStore((s) => s.dryRunMode);
  const setDryRunMode = useAppStore((s) => s.setDryRunMode);
  const targetMatches = useAppStore((s) => s.targetMatches);
  const setTargetMatches = useAppStore((s) => s.setTargetMatches);
  const [targetDraft, setTargetDraft] = useState(() => (targetMatches > 0 ? String(targetMatches) : ""));
  const [recordingAction, setRecordingAction] = useState<string | null>(null);
  const importRef = useRef<HTMLInputElement>(null);
  const [elevating, setElevating] = useState(false);
  const [autoElevate, setAutoElevate] = useState<AutoElevateStatus | null>(null);
  const [togglingAutoElevate, setTogglingAutoElevate] = useState(false);
  const [confirmingReset, setConfirmingReset] = useState(false);
  const resetTimerRef = useRef<number | null>(null);
  useEffect(() => {
    setTargetDraft(targetMatches > 0 ? String(targetMatches) : "");
  }, [targetMatches]);
  useEffect(() => {
    if (!isTauriEnv()) return;
    let cancelled = false;
    const load = () => { void getAutoElevateStatus().then((st) => { if (!cancelled && st) setAutoElevate(st); }).catch(() => {}); };
    load();
    const timer = window.setTimeout(load, 1800);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [gameStatus.is_admin]);
  useEffect(() => () => { if (resetTimerRef.current !== null) window.clearTimeout(resetTimerRef.current); }, []);
  useEffect(() => { void refreshHotkeyStatuses(); }, [refreshHotkeyStatuses]);
  useEffect(() => {
    if (!recordingAction) return;
    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault(); e.stopPropagation();
      if (e.key === "Escape" && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey) { setRecordingAction(null); return; }
      if (["Control", "Shift", "Alt", "Meta", "OS"].includes(e.key)) return;
      const mods: string[] = [];
      if (e.ctrlKey) mods.push("Ctrl");
      if (e.altKey) mods.push("Alt");
      if (e.shiftKey) mods.push("Shift");
      if (e.metaKey) mods.push("Super");
      const keyName = mapCodeToKeyName(e);
      const isFunctionKey = /^F([1-9]|1[0-2])$/.test(keyName);
      if (mods.length === 0 && !isFunctionKey) {
        showToast("除 F1–F12 外，快捷键必须包含修饰键（Ctrl / Alt / Shift / Win）");
        return;
      }
      const accel = [...mods, keyName].join("+");
      const action = recordingAction;
      const normalizedNew = accel.toLowerCase();
      const conflictRow = HOTKEY_ROWS.find((row) => {
        if (row.action === action) return false;
        const existing = (preferences.hotkeys[row.action] || row.fallback).trim().toLowerCase();
        return existing === normalizedNew;
      });
      if (conflictRow) {
        showToast(`快捷键 ${accel} 已被「${conflictRow.title}」占用`);
        return;
      }
      setRecordingAction(null);
      void updateHotkeys({ [action]: accel });
    };
    const onPointerDown = (e: PointerEvent) => {
      if (e.target instanceof Element && e.target.closest("[data-hotkey-recorder]")) return;
      setRecordingAction(null);
    };
    const onBlur = () => setRecordingAction(null);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("blur", onBlur);
    };
  }, [recordingAction, preferences.hotkeys, showToast, updateHotkeys]);
  const commitTargetMatches = () => {
    const raw = targetDraft.trim();
    if (!raw) {
      setTargetMatches(0);
      setTargetDraft("");
      return;
    }
    const parsed = Number(raw);
    const clamped = Number.isFinite(parsed) ? Math.max(0, Math.min(999, Math.trunc(parsed))) : 0;
    setTargetMatches(clamped);
    setTargetDraft(clamped > 0 ? String(clamped) : "");
  };
  const handleRelaunchAdmin = async () => {
    setElevating(true);
    try { await relaunchAsAdmin(); } catch (e) { showToast(formatError(e, "未能以管理员身份重启")); } finally { setElevating(false); }
  };
  const handleToggleAutoElevate = async (nextEnabled: boolean) => {
    setTogglingAutoElevate(true);
    try {
      const nextStatus = await setAutoElevateEnabled(nextEnabled);
      setAutoElevate(nextStatus);
      if (nextStatus.auto_elevate_enabled === nextEnabled) {
        showToast(nextEnabled ? "已启用后续启动免 UAC 自动管理员授权" : "已撤销后续启动免 UAC 自动管理员授权");
      } else {
        showToast(nextStatus.elevation_reason || (nextEnabled ? "未满足免 UAC 条件，未能启用" : "撤销免 UAC 未生效"));
      }
    } catch (e) { showToast(formatError(e, nextEnabled ? "启用自动管理员授权失败" : "撤销自动管理员授权失败")); }
    finally { setTogglingAutoElevate(false); }
  };
  const handleExportConfig = async () => {
    try {
      const blob = new Blob([JSON.stringify(await apiClient.exportUserConfig(), null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "currency_war_profile.json"; a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 10000);
      showToast("已导出用户配置文件");
    } catch (e) { showToast(formatError(e, "导出失败")); }
  };
  const handleImportConfig = async (file: File | undefined) => {
    if (!file) return;
    try {
      await apiClient.importUserConfig(JSON.parse(await file.text()) as Record<string, unknown>);
      await bootstrap();
      showToast(`已导入配置：${file.name}`);
    } catch (e) { showToast(formatError(e, "导入配置失败")); }
  };
  const handleResetDefaults = async () => {
    if (!confirmingReset) {
      setConfirmingReset(true);
      resetTimerRef.current = window.setTimeout(() => { resetTimerRef.current = null; setConfirmingReset(false); }, 6000);
      return;
    }
    setConfirmingReset(false);
    if (resetTimerRef.current !== null) { window.clearTimeout(resetTimerRef.current); resetTimerRef.current = null; }
    try {
      const res = await apiClient.resetUserDefaults();
      document.documentElement.setAttribute("data-theme", res.preferences.theme);
      useAppStore.setState({ preferences: res.preferences, tools: res.tools });
      if (isTauriEnv()) await updateHotkeys(res.preferences.hotkeys);
      showToast("已恢复默认设置");
    } catch (e) { showToast(formatError(e, "恢复默认失败")); }
  };
  // 启停过渡态：后端正在切换运行态，演练模式开关等写入型控件必须禁用，避免中途改态造成竞态
  const engineTransitioning = engineStatus.state === "starting" || engineStatus.state === "stopping";
  const engineTone =
    engineStatus.state === "running" ? "ok" : engineStatus.state === "paused" ? "accent"
      : engineStatus.state === "starting" ? "accent" : engineStatus.state === "stopping" ? "warn"
        : engineStatus.state === "error" || engineStatus.state === "aborted" ? "danger" : "default";
  const engineRows: EngineRow[] = [
    { label: "引擎状态", value: engineTransitioning ? `${engineStatus.text}（状态切换中…）` : engineStatus.text, tone: engineTone },
    { label: "运行模式", value: engineStatus.dry_run ? "演练模式（不发送真实输入）" : "实际控制", tone: engineStatus.dry_run ? "warn" : "ok" },
    { label: "启动阻塞原因", value: engineStatus.block_reason || "无", tone: engineStatus.block_reason ? "warn" : "ok" },
  ];
  const hudSwitches: SwitchRowDef[] = [
    { key: "auto_show_hud", title: "启动后在游戏右上角固定跟随显示悬浮窗", desc: "跟随游戏窗口移动，停止对局时自动隐藏", label: "启动后显示悬浮窗", checked: preferences.auto_show_hud, patch: (next) => ({ auto_show_hud: next }) },
    { key: "hud_shop_highlight", title: "在商店槽位标注推荐买入角色", desc: "HUD 中显示「买」推荐行", label: "标注推荐买入角色", checked: preferences.hud_shop_highlight, patch: (next) => ({ hud_shop_highlight: next }) },
  ];
  const hotkeyConflicts = hotkeyStatuses.filter((item) => !item.registered);
  const hotkeyHint = hotkeyConflicts.length > 0
    ? `注册失败：${hotkeyConflicts.map((item) => `${item.accelerator || item.action}（${item.error || "系统占用"}）`).join("；")}`
    : "重新向系统注册当前快捷键；失败会在此显示具体冲突原因";
  return (
    <div className="max-w-[880px] space-y-3">
      <Panel title="外观">
        <Row title="界面色系" desc="深色 / 浅色主题即时生效并保存到本地配置">
          <Segmented<ThemeMode> value={preferences.theme} onChange={(next) => void setTheme(next)} ariaLabel="界面色系" options={THEME_OPTIONS} />
        </Row>
      </Panel>
      <Panel title="对局控制">
        <Row title="定量局数上限" desc="达到设定局数后自动暂停；留空或填 0 表示无限局（0–999）">
          <input
            type="text"
            inputMode="numeric"
            value={targetDraft}
            placeholder="∞"
            aria-label="定量局数上限"
            onChange={(e) => setTargetDraft(e.target.value.replace(/[^0-9]/g, "").slice(0, 3))}
            onBlur={commitTargetMatches}
            onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }}
            className="field font-mono-code num w-20 text-center"
          />
          <span className="text-[11px] text-fg-3">局</span>
        </Row>
      </Panel>
      <Panel title="悬浮窗">
        {hudSwitches.map((item) => (
          <Row key={item.key} title={item.title} desc={item.desc}>
            <Switch checked={item.checked} onChange={(next) => void updatePreferences(item.patch(next))} label={item.label} />
          </Row>
        ))}
      </Panel>
      <Panel title="快捷键" meta="全局生效，无需窗口置顶">
        {HOTKEY_ROWS.map((hotkey) => (
          <Row key={hotkey.action} title={hotkey.title} tone={hotkey.danger ? "danger" : undefined}>
            <HotkeyBadge status={hotkeyStatuses.find((item) => normalizeHotkeyAction(item.action) === hotkey.action)} />
            <button
              type="button"
              data-hotkey-recorder={hotkey.action}
              onClick={() => setRecordingAction((cur) => (cur === hotkey.action ? null : hotkey.action))}
              title="点击后按下新快捷键组合（Esc 取消）"
              className="rounded transition-opacity hover:opacity-80"
            >
              <Kbd>{recordingAction === hotkey.action ? "请按键…" : (preferences.hotkeys[hotkey.action] || hotkey.fallback)}</Kbd>
            </button>
          </Row>
        ))}
        <Row title="重新注册全局快捷键" desc={hotkeyHint}>
          <Button size="sm" variant="secondary" onClick={() => void updateHotkeys(preferences.hotkeys)}>重新注册</Button>
        </Row>
      </Panel>
      <Panel title="权限与安全">
        <Row title="模拟输入权限" desc={gameStatus.is_admin ? "管理员权限已就绪，Win32 模拟输入可用" : "普通权限下模拟鼠标/键盘会被系统拦截"}>
          <span className={`text-[11px] ${gameStatus.is_admin ? "text-ok" : "text-danger"}`}>{gameStatus.is_admin ? "管理员" : "普通用户"}</span>
          {!gameStatus.is_admin && <Button size="sm" variant="primary" onClick={() => void handleRelaunchAdmin()} disabled={elevating}>{elevating ? "提权中…" : "以管理员重启"}</Button>}
        </Row>
        <Row title="后续启动自动管理员授权（免 UAC）" desc={autoElevate?.elevation_reason || "通过计划任务在启动时自动提权"}>
          {autoElevate?.elevation_mode !== undefined && <span className="text-[11px] text-fg-3 shrink-0">{ELEVATION_MODE_LABEL[autoElevate.elevation_mode]}</span>}
          {autoElevate ? (
            <Switch
              checked={autoElevate.auto_elevate_enabled}
              disabled={togglingAutoElevate || !canToggleAutoElevate(autoElevate)}
              onChange={(next) => void handleToggleAutoElevate(next)}
              label="自动管理员授权"
            />
          ) : <span className="text-[11px] text-fg-3">仅桌面端可配置</span>}
        </Row>
        <Row title="非游戏窗口置顶时暂停操作" desc="前台安全守护，强制开启且不可关闭"><ReadonlyFlag text="已强制开启" /></Row>
        <Row title="游戏关闭时自动停止并退出程序">
          <Switch checked={preferences.exit_with_game} onChange={(next) => void updatePreferences({ exit_with_game: next })} label="游戏关闭时退出程序" />
        </Row>
        <Row title="演练模式（不控制键鼠）" desc={engineTransitioning ? "引擎状态切换中，请稍候再修改" : "开启后仅执行视觉识别与决策建议，不向游戏发送真实键鼠输入"}>
          <Switch checked={dryRunMode} disabled={engineStatus.state === "running" || engineStatus.state === "paused" || engineTransitioning} onChange={(next) => setDryRunMode(next)} label="演练模式" />
        </Row>
        <Row title="关闭主窗口行为"><ReadonlyFlag text="完全退出" /></Row>
      </Panel>
      <Panel title="游戏检测">
        <Row title="检测结果" desc={gameStatus.message}>
          <span className={`text-[11px] ${gameStatus.detected ? "text-ok" : "text-fg-3"}`}>{gameStatus.detected ? "已检测到游戏窗口" : "未检测到"}</span>
        </Row>
        <Row title="进程与窗口">
          <span className="text-[11px] font-mono-code num text-fg-2">PID {gameStatus.pid ?? "--"}</span>
          <span className="text-[11px] font-mono-code num text-fg-2">{gameStatus.width > 0 ? `${gameStatus.width}×${gameStatus.height}` : "--"}</span>
        </Row>
        <Row title="重新检测">
          <Button size="sm" variant="secondary" icon={<RefreshCw className="w-3 h-3" />} onClick={() => void recheckGame()}>重新检测</Button>
        </Row>
      </Panel>
      {backendState.state === "failed" && (
        <Panel title="本地服务诊断" meta="后端启动失败">
          <Row title="失败原因" desc={backendState.reason || "Python 后端进程未能启动，请查看日志定位"}>
            <span className="text-[11px] text-danger">failed</span>
          </Row>
          {backendState.log_path !== undefined && (
            <Row title="后端日志路径">
              <span className="text-[11px] font-mono-code text-fg-2 break-all text-right max-w-[380px]">{backendState.log_path}</span>
            </Row>
          )}
        </Panel>
      )}
      <EngineSection rows={engineRows} />
      <Panel title="数据">
        <Row title="导出 / 导入配置" desc="包含偏好、道具开关与留牌名单">
          <input ref={importRef} type="file" accept="application/json,.json" className="hidden" onChange={(e) => { void handleImportConfig(e.target.files?.[0]); e.target.value = ""; }} />
          <Button size="sm" variant="secondary" icon={<Download className="w-3 h-3" />} onClick={() => void handleExportConfig()}>导出配置</Button>
          <Button size="sm" variant="secondary" icon={<Upload className="w-3 h-3" />} onClick={() => importRef.current?.click()}>导入配置</Button>
        </Row>
        <Row title="恢复默认" desc="清空本地偏好与道具开关，需再次点击确认">
          <Button
            size="sm" variant={confirmingReset ? "ghost" : "secondary"} className={confirmingReset ? "text-white" : ""}
            style={confirmingReset ? { background: "var(--danger)", borderColor: "var(--danger)" } : undefined}
            icon={<RotateCcw className="w-3 h-3" />} onClick={() => void handleResetDefaults()}
          >
            {confirmingReset ? "再次点击确认" : "恢复默认"}
          </Button>
        </Row>
      </Panel>
      {extensions.length > 0 && (
        <Panel title="扩展">
          {extensions.map((ext) => (
            <Row key={ext.id} title={ext.name} desc={ext.description || undefined}>
              <span className="text-[11px] font-mono-code text-fg-2">{ext.prefix}</span>
              <span className="text-[11px] font-mono-code num text-fg-3">v{ext.version}</span>
            </Row>
          ))}
        </Panel>
      )}
    </div>
  );
}
