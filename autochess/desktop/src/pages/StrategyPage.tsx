import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { Check, ExternalLink, Plus, Search, Trash2 } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { Button, EmptyState, Panel, Segmented } from "../components/ui";
import { apiClient } from "../services/apiClient";
import { openExternalUrl } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import type { WeightItem } from "../types/api";
import { formatError } from "../utils/format";
type RightTab = "environment" | "strategy" | "aliases";
const TAB_OPTIONS = [["environment", "环境"], ["strategy", "策略"], ["aliases", "简称"]] as const;
const SLIDER_COMMIT_KEYS = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"]);
const costVar = (cost: number): string => `var(--cost-${Math.max(1, Math.min(5, cost || 1))})`;
export function StrategyPage() {
  const { seasonCatalog, toggleWishlistHero, updateWeight, showToast } = useAppStore(
    useShallow((s) => ({ seasonCatalog: s.seasonCatalog, toggleWishlistHero: s.toggleWishlistHero, updateWeight: s.updateWeight, showToast: s.showToast })),
  );
  const [rightTab, setRightTab] = useState<RightTab>("environment");
  const [keyword, setKeyword] = useState("");
  const [aliases, setAliases] = useState<Record<string, string>>({});
  const [newAlias, setNewAlias] = useState("");
  const [newTarget, setNewTarget] = useState("");
  const [confirmOverwriteAlias, setConfirmOverwriteAlias] = useState<{ alias: string; target: string } | null>(null);
  const [confirmDeleteKey, setConfirmDeleteKey] = useState<string | null>(null);
  const deleteConfirmTimerRef = useRef<number | null>(null);
  const [drafts, setDrafts] = useState<Record<string, number>>({});
  useEffect(() => {
    let cancelled = false;
    void apiClient.getAliases()
      .then((res) => { if (!cancelled) setAliases(res.aliases || {}); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [rightTab, seasonCatalog]);
  useEffect(() => () => {
    if (deleteConfirmTimerRef.current !== null) window.clearTimeout(deleteConfirmTimerRef.current);
  }, []);
  const highCost = seasonCatalog?.high_cost_characters || [];
  const wishlist = seasonCatalog?.wishlist || [];
  const weightKind: "environment" | "strategy" = rightTab === "strategy" ? "strategy" : "environment";
  const filteredWeights = useMemo(() => {
    if (rightTab === "aliases") return [] as WeightItem[];
    const source = weightKind === "environment" ? seasonCatalog?.environments || [] : seasonCatalog?.strategies || [];
    const q = keyword.trim().toLowerCase();
    if (!q) return source;
    return source.filter((item) => item.title.toLowerCase().includes(q) || item.description.toLowerCase().includes(q) || item.rarity.toLowerCase().includes(q));
  }, [seasonCatalog, rightTab, weightKind, keyword]);
  const [weightLimit, setWeightLimit] = useState(60);
  const visibleWeights = filteredWeights.slice(0, weightLimit);
  const filteredAliases = useMemo(() => {
    const q = keyword.trim().toLowerCase();
    return Object.entries(aliases).filter(([k, v]) => !q || k.toLowerCase().includes(q) || v.toLowerCase().includes(q));
  }, [aliases, keyword]);
  const openStudio = async () => {
    try {
      await apiClient.syncAuthToken();
      await openExternalUrl(apiClient.studioUrl());
    } catch (e) {
      showToast(formatError(e, "无法打开高级调参工作台"));
    }
  };
  const handleAddAlias = async () => {
    const alias = newAlias.trim();
    const target = newTarget.trim();
    if (!alias || !target) {
      showToast(!alias ? "请输入简称" : "请输入完整名称");
      return;
    }
    const existing = Object.prototype.hasOwnProperty.call(aliases, alias) ? aliases[alias] : undefined;
    if (existing !== undefined) {
      if (existing === target) {
        showToast(`简称「${alias}」已指向「${target}」`);
        return;
      }
      const confirmed = confirmOverwriteAlias?.alias === alias && confirmOverwriteAlias?.target === target;
      if (!confirmed) {
        setConfirmOverwriteAlias({ alias, target });
        showToast(`简称「${alias}」已存在（当前→${existing}），再次点击确认覆盖`);
        return;
      }
    }
    setConfirmOverwriteAlias(null);
    try {
      const res = await apiClient.upsertAlias(alias, target);
      setAliases(res.aliases); setNewAlias(""); setNewTarget("");
      showToast("已保存简称映射");
    } catch (e) { showToast(formatError(e, "保存简称失败")); }
  };
  const handleDeleteAlias = async (key: string) => {
    if (confirmDeleteKey !== key) {
      setConfirmDeleteKey(key);
      if (deleteConfirmTimerRef.current !== null) window.clearTimeout(deleteConfirmTimerRef.current);
      deleteConfirmTimerRef.current = window.setTimeout(() => {
        deleteConfirmTimerRef.current = null;
        setConfirmDeleteKey((cur) => (cur === key ? null : cur));
      }, 5000);
      showToast(`再次点击确认删除简称「${key}」`);
      return;
    }
    if (deleteConfirmTimerRef.current !== null) {
      window.clearTimeout(deleteConfirmTimerRef.current);
      deleteConfirmTimerRef.current = null;
    }
    setConfirmDeleteKey(null);
    try {
      setAliases((await apiClient.deleteAlias(key)).aliases);
      showToast(`已删除简称「${key}」`);
    } catch (e) { showToast(formatError(e, "删除失败")); }
  };
  const commitWeight = (kind: "environment" | "strategy", title: string, currentWeight: number) => {
    const draftKey = `${kind}:${title}`;
    const value = drafts[draftKey];
    if (value === undefined) return;
    setDrafts((prev) => { if (!(draftKey in prev)) return prev; const next = { ...prev }; delete next[draftKey]; return next; });
    if (value !== currentWeight) void updateWeight(kind, title, value);
  };
  const isConfirmingOverwrite = confirmOverwriteAlias !== null
    && confirmOverwriteAlias.alias === newAlias.trim()
    && confirmOverwriteAlias.target === newTarget.trim();
  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <Panel className="lg:col-span-5" title="高费留牌" meta={`已选 ${wishlist.length}`}>
        <p className="text-[11px] text-fg-3 mb-2">
          个人偏好优先于 Studio <code className="font-mono-code">season_rules.yaml</code> 赛季规则
        </p>
        {highCost.length === 0 ? <EmptyState title="正在加载当前赛季角色数据…" /> : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2 max-h-[430px] overflow-y-auto pr-1">
            {highCost.map((character) => {
              const locked = wishlist.includes(character.name);
              const costLabel = character.costs.length > 1 ? `${character.costs.join("/")}费` : `${character.cost}费`;
              const bondsTitle = `${costLabel} · ${character.multi_bonds.join("/")}`;
              return (
                <button key={character.id} onClick={() => void toggleWishlistHero(character.name)} aria-pressed={locked}
                  className="relative text-left p-2 rounded-md transition-colors"
                  style={{ background: "var(--inset)", border: `1px solid ${locked ? "var(--accent-line)" : "var(--border)"}` }}>
                  {locked && <Check className="absolute top-1.5 right-1.5 w-3 h-3" style={{ color: "var(--accent)" }} />}
                  <div className="text-[12px] truncate pr-4" title={character.name} style={locked ? { color: "var(--accent)" } : undefined}>{character.name}</div>
                  <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-fg-3 min-w-0">
                    <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: costVar(character.cost) }} />
                    <span className="truncate" title={bondsTitle}>{costLabel} · {character.multi_bonds.slice(0, 2).join("/")}</span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </Panel>
      <Panel
        className="lg:col-span-7"
        title={rightTab === "aliases" ? "简称映射维护" : "投资环境与策略权重"}
        actions={
          <>
            <Button variant="ghost" size="sm" icon={<ExternalLink className="w-3 h-3" />} onClick={() => void openStudio()} title="高级调参工作台（角色/羁绊/装备/规则）" aria-label="高级调参工作台（角色/羁绊/装备/规则）">高级调参</Button>
            <Segmented<RightTab> value={rightTab} onChange={(next) => { setRightTab(next); setKeyword(""); setWeightLimit(60); setConfirmDeleteKey(null); }} ariaLabel="配置分类" options={TAB_OPTIONS} />
            <label className="field flex items-center gap-1.5 w-28 lg:w-40">
              <Search className="w-3 h-3 shrink-0 text-fg-3" />
              <input value={keyword} onChange={(e) => setKeyword(e.target.value)} placeholder={rightTab === "aliases" ? "搜索简称…" : "筛选…"} className="w-full bg-transparent outline-none text-[12px] text-fg placeholder:text-fg-4" />
            </label>
          </>
        }
      >
        {rightTab === "aliases" ? (
          <div className="space-y-2.5">
            <div className="flex flex-wrap gap-2">
              <input value={newAlias} onChange={(e) => { setNewAlias(e.target.value); setConfirmOverwriteAlias(null); }} onKeyDown={(e) => { if (e.key === "Enter") void handleAddAlias(); }} placeholder="简称（如 bst）" className="field font-mono-code w-32 min-w-0" />
              <input value={newTarget} onChange={(e) => { setNewTarget(e.target.value); setConfirmOverwriteAlias(null); }} onKeyDown={(e) => { if (e.key === "Enter") void handleAddAlias(); }} placeholder="完整名称（如 不死途）" className="field flex-1 min-w-[140px]" />
              <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={() => void handleAddAlias()}>{isConfirmingOverwrite ? "确认覆盖" : "添加"}</Button>
            </div>
            {filteredAliases.length === 0 ? <EmptyState title="暂无简称映射" hint="录入后可用于对局播报的简称识别" /> : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 max-h-[360px] overflow-y-auto pr-1">
                {filteredAliases.map(([key, value]) => {
                  const confirming = confirmDeleteKey === key;
                  return (
                    <div key={key} className="group card-inset px-2.5 py-1.5 flex items-center justify-between gap-2">
                      <div className="min-w-0 truncate text-[12px]" title={`${key} → ${value}`}><span className="font-mono-code text-accent">{key}</span><span className="mx-1.5 text-fg-3">→</span><span className="text-fg">{value}</span></div>
                      <button
                        onClick={() => void handleDeleteAlias(key)}
                        className={`btn btn-danger shrink-0 transition-opacity ${confirming ? "px-1.5 py-0.5 text-[11px] opacity-100" : "btn-icon opacity-0 group-hover:opacity-100 focus-visible:opacity-100"}`}
                        title={confirming ? "再次点击确认删除" : "删除简称映射"}
                        aria-label={confirming ? `确认删除 ${key}` : `删除 ${key}`}
                      >
                        {confirming ? "确认删除" : <Trash2 className="w-3 h-3" />}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
              {visibleWeights.length === 0 ? <EmptyState title="没有匹配的条目" hint="换个关键词试试" /> : visibleWeights.map((item) => {
                const draftKey = `${weightKind}:${item.title}`;
                const value = drafts[draftKey] ?? item.weight;
                return (
                  <div key={draftKey} className="card-inset p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-baseline gap-1.5 min-w-0">
                        <span className="text-[12px] text-fg truncate" title={item.title}>{item.title}</span>
                        {item.rarity && <span className="text-[11px] text-fg-3 shrink-0">{item.rarity}</span>}
                        <span className="text-[11px] font-mono-code text-fg-3 shrink-0">{item.tier}</span>
                      </div>
                      <span className="text-[12px] font-mono-code num text-accent shrink-0 w-[3ch] text-right">{value}</span>
                    </div>
                    {item.description && <p className="text-[11px] text-fg-3 truncate" title={item.description}>{item.description}</p>}
                    <input type="range" min={0} max={100} step={1} value={value} aria-label={`${item.title} 权重`} className="range w-full"
                      style={{ "--pct": `${value}%` } as CSSProperties}
                      onChange={(e) => { const next = Number(e.target.value); setDrafts((prev) => ({ ...prev, [draftKey]: next })); }}
                      onPointerUp={() => commitWeight(weightKind, item.title, item.weight)}
                      onKeyUp={(e) => { if (SLIDER_COMMIT_KEYS.has(e.key)) commitWeight(weightKind, item.title, item.weight); }}
                      onBlur={() => commitWeight(weightKind, item.title, item.weight)} />
                  </div>
                );
              })}
            </div>
            <div className="flex items-center justify-between text-[11px] text-fg-3 num pt-1 border-t border-line">
              <span>显示 {visibleWeights.length} / {filteredWeights.length}</span>
              {visibleWeights.length < filteredWeights.length && (
                <Button variant="ghost" onClick={() => setWeightLimit((n) => n + 80)}>加载更多</Button>
              )}
            </div>
          </div>
        )}
      </Panel>
    </div>
  );
}
