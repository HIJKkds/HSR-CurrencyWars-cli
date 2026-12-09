import { Play, Trash2, History } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../../store/appStore";

function formatSavedTime(ts?: number): string {
  if (!ts || !Number.isFinite(ts)) return "";
  const diffSec = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (diffSec < 60) return "刚刚保存";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前保存`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前保存`;
  return new Date(ts * 1000).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

export function SavedSessionBanner() {
  const { savedSession, engineStatus, pendingAction, resumeSavedSession, deleteSavedSession } = useAppStore(
    useShallow((s) => ({
      savedSession: s.savedSession,
      engineStatus: s.engineStatus,
      pendingAction: s.pendingAction,
      resumeSavedSession: s.resumeSavedSession,
      deleteSavedSession: s.deleteSavedSession,
    })),
  );

  if (!savedSession?.exists || engineStatus.state !== "idle") return null;

  const busy = pendingAction !== null;
  const stageLabel = savedSession.stage ? savedSession.stage : `第 ${savedSession.round_num ?? 1} 回合`;
  const roles = (savedSession.field_roles ?? []).slice(0, 6);
  const popText =
    savedSession.current_pop != null && savedSession.max_pop != null
      ? `${savedSession.current_pop}/${savedSession.max_pop}`
      : savedSession.current_pop != null
        ? `${savedSession.current_pop}`
        : null;

  return (
    <section
      className="card px-3.5 py-2.5 flex flex-col gap-2 md:flex-row md:items-center md:justify-between"
      style={{ borderColor: "color-mix(in srgb, var(--accent) 42%, var(--border))" }}
    >
      <div className="min-w-0 flex items-start gap-2.5">
        <span
          className="mt-0.5 w-6 h-6 rounded-md flex items-center justify-center shrink-0"
          style={{ background: "color-mix(in srgb, var(--accent) 16%, transparent)", color: "var(--accent)" }}
        >
          <History className="w-3.5 h-3.5" />
        </span>
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[12px]">
            <span className="font-semibold text-fg">检测到最近一局未完对局存档</span>
            <span className="font-mono-code text-accent font-medium">{stageLabel}</span>
            {savedSession.hp != null && <span className="text-fg-2">生命 {savedSession.hp}</span>}
            {savedSession.gold != null && <span className="text-fg-2">金币 {savedSession.gold}</span>}
            {popText && <span className="text-fg-2">人口 {popText}</span>}
            {savedSession.main_bond && <span className="text-fg-2">羁绊倾向 {savedSession.main_bond}</span>}
            {savedSession.locked_primary_carry && (
              <span className="text-fg-2">主C {savedSession.locked_primary_carry}</span>
            )}
            <span className="text-[11px] text-fg-3">{formatSavedTime(savedSession.updated_at)}</span>
          </div>
          {roles.length > 0 && (
            <div className="mt-1 flex flex-wrap gap-1 text-[11px] text-fg-2">
              {roles.map((u, idx) => (
                <span
                  key={`${u.role_name}-${idx}`}
                  className="px-1.5 py-0.5 rounded border border-line"
                  style={{ background: "var(--surface-2)" }}
                >
                  {u.role_name}
                  {u.star > 1 ? ` ${u.star}★` : ""}
                </span>
              ))}
              {(savedSession.field_roles?.length ?? 0) > roles.length && (
                <span className="text-fg-3 self-center">
                  +{(savedSession.field_roles?.length ?? 0) - roles.length}
                </span>
              )}
            </div>
          )}
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          disabled={busy}
          onClick={() => void resumeSavedSession()}
          className="btn-primary h-7 px-2.5 text-[12px] inline-flex items-center gap-1.5 disabled:opacity-50"
          title="加载最近一局记忆并从当前进度继续自动对局"
        >
          <Play className="w-3 h-3" />
          <span>从该进度继续打</span>
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => void deleteSavedSession()}
          className="btn-ghost h-7 px-2.5 text-[12px] inline-flex items-center gap-1 text-fg-2 hover:text-danger disabled:opacity-50"
          title="手动删除本地保存的最近一局存档"
        >
          <Trash2 className="w-3 h-3" />
          <span>删除存档</span>
        </button>
      </div>
    </section>
  );
}
