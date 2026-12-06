import { useMemo, useRef, useState } from "react";
import { Copy, FileText, Plus, Search, Trash2, X } from "lucide-react";
import { Button, EmptyState, Panel, Segmented, Switch } from "../../components/ui";
import { studioApi } from "../../services/studioApi";
import type { CustomSpecialRule, SpecialRuleCatalogItem, SpecialRuleNote, SpecialRuleNotesData } from "../../types/studio";

type RuleTab = "halo" | "environment" | "strategy" | "partner" | "custom";
type StatusFilter = "all" | "noted" | "pending" | "applied" | "unnoted" | "no_sys";

const QUICK_PHRASES = [
  ["优先给主C", "优先给主C；"],
  ["禁止给主C", "禁止给主C，只给工具人；"],
  ["禁卖禁上", "禁止出售且不要上场；"],
  ["卡低级追三", "不要买经验，卡低等级搜三星；"],
  ["速升拉人口", "全力升人口走高费上限；"],
  ["留备战席空位", "留至少 2 个备战席空位；"],
  ["低血解除囤钱", "低血量(<35)解除囤钱限制全力提战力；"],
  ["高优必拿", "优先级很高，看到必拿；"],
  ["尽量避坑", "陷阱/副作用大，尽量别选；"],
] as const;

const CUSTOM_SCOPES = ["全局运营", "首领对策", "组合联动", "装备合成", "站位与备战席", "其他"] as const;

interface Props {
  data: SpecialRuleNotesData;
  autosave: boolean;
  onToggleAutosave: (v: boolean) => void;
  onChange: (next: SpecialRuleNotesData) => void;
  onSaveNow: (silent?: boolean) => Promise<void>;
  onNotify: (msg: string) => void;
}

const noteKey = (category: string, itemId: string) => `${category}::${itemId}`;

export function SpecialRulesEditor({ data, autosave, onToggleAutosave, onChange, onSaveNow, onNotify }: Props) {
  const [tab, setTab] = useState<RuleTab>("halo");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [rarityFilter, setRarityFilter] = useState("");
  const [search, setSearch] = useState("");
  const [customScope, setCustomScope] = useState<string>("全局运营");
  const [customTitle, setCustomTitle] = useState("");
  const [customPriority, setCustomPriority] = useState<"high" | "medium" | "low">("medium");
  const [customDesc, setCustomDesc] = useState("");
  const [mdModalOpen, setMdModalOpen] = useState(false);
  const [mdContent, setMdContent] = useState("");
  const lastTargetRef = useRef<{ kind: "item"; item: SpecialRuleCatalogItem } | { kind: "custom"; id: string } | { kind: "new_custom" } | null>(null);

  const catalog = data.catalog || { halo: [], environment: [], strategy: [], partner: [] };
  const notes = data.notes || {};
  const customRules = data.custom_rules || [];

  const stats = useMemo(() => {
    const cats: Array<"halo" | "environment" | "strategy" | "partner"> = ["halo", "environment", "strategy", "partner"];
    let total = 0,
      noted = 0,
      pending = 0,
      applied = 0,
      nosys = 0;
    const pendingByTab: Record<RuleTab, number> = { halo: 0, environment: 0, strategy: 0, partner: 0, custom: 0 };
    cats.forEach((c) => {
      (catalog[c] || []).forEach((it) => {
        total++;
        if (!it.has_system_rule) nosys++;
        const n = notes[noteKey(c, it.item_id)];
        if (n && n.natural_rule.trim()) {
          noted++;
          if (n.status === "pending") {
            pending++;
            pendingByTab[c]++;
          } else if (n.status === "applied") {
            applied++;
          }
        }
      });
    });
    customRules.forEach((cr) => {
      if (cr.natural_rule.trim()) {
        noted++;
        if (cr.status === "pending") {
          pending++;
          pendingByTab.custom++;
        } else if (cr.status === "applied") {
          applied++;
        }
      }
    });
    return { total, noted, pending, applied, nosys, custom: customRules.length, pendingByTab };
  }, [catalog, notes, customRules]);

  const upsertNote = (item: SpecialRuleCatalogItem, patch: Partial<SpecialRuleNote>) => {
    const key = noteKey(item.category, item.item_id);
    const prev: SpecialRuleNote = notes[key] || {
      category: item.category,
      item_id: String(item.item_id),
      title: item.title,
      natural_rule: "",
      status: "pending",
      priority: "medium",
    };
    const nextNote: SpecialRuleNote = { ...prev, ...patch, title: item.title, updated_at: new Date().toISOString() };
    const nextNotes = { ...notes };
    if (!nextNote.natural_rule.trim() && nextNote.status === "pending") delete nextNotes[key];
    else nextNotes[key] = nextNote;
    onChange({ ...data, notes: nextNotes });
  };

  const updateCustom = (id: string, patch: Partial<CustomSpecialRule>) => {
    onChange({
      ...data,
      custom_rules: customRules.map((c) => (c.id === id ? { ...c, ...patch, updated_at: new Date().toISOString() } : c)),
    });
  };

  const addCustomRule = () => {
    const title = customTitle.trim();
    const desc = customDesc.trim();
    if (!title || !desc) {
      onNotify("请填写规则标题与自然语言描述");
      return;
    }
    const created: CustomSpecialRule = {
      id: `custom_${Date.now()}`,
      scope: customScope,
      title,
      natural_rule: desc,
      status: "pending",
      priority: customPriority,
      updated_at: new Date().toISOString(),
    };
    onChange({ ...data, custom_rules: [created, ...customRules] });
    setCustomTitle("");
    setCustomDesc("");
    onNotify("已添加自由规则");
  };

  const insertPhrase = (phrase: string) => {
    const target = lastTargetRef.current;
    if (!target) {
      onNotify("请先点击任意输入框，再点击快捷短语");
      return;
    }
    if (target.kind === "new_custom") {
      setCustomDesc((prev) => prev + phrase);
    } else if (target.kind === "custom") {
      const cr = customRules.find((x) => x.id === target.id);
      if (cr) updateCustom(cr.id, { natural_rule: (cr.natural_rule || "") + phrase });
    } else {
      const cur = notes[noteKey(target.item.category, target.item.item_id)];
      upsertNote(target.item, { natural_rule: (cur?.natural_rule || "") + phrase });
    }
  };

  const openExportMd = async () => {
    await onSaveNow(true);
    setMdModalOpen(true);
    setMdContent("正在生成 Markdown 清单…");
    try {
      setMdContent(await studioApi.exportSpecialRuleNotesMd());
    } catch (e) {
      setMdContent(`生成失败: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const visibleCatalog = useMemo(() => {
    if (tab === "custom") return [];
    const list = catalog[tab] || [];
    const tokens = search.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return list
      .filter((item) => {
        const n = notes[noteKey(item.category, item.item_id)];
        const hasText = Boolean(n && n.natural_rule.trim());
        if (statusFilter === "noted" && !hasText) return false;
        if (statusFilter === "pending" && !(hasText && n?.status === "pending")) return false;
        if (statusFilter === "applied" && !(hasText && n?.status === "applied")) return false;
        if (statusFilter === "unnoted" && hasText) return false;
        if (statusFilter === "no_sys" && item.has_system_rule) return false;
        if (tab === "strategy" && rarityFilter && !(item.rarity || "").includes(rarityFilter)) return false;
        if (tokens.length > 0) {
          const hay = `${item.title} ${item.item_id} ${item.official_description} ${item.system_notes} ${item.system_summary} ${n?.natural_rule || ""}`.toLowerCase();
          if (!tokens.every((t) => hay.includes(t))) return false;
        }
        return true;
      })
      .sort((a, b) => {
        const na = notes[noteKey(a.category, a.item_id)];
        const nb = notes[noteKey(b.category, b.item_id)];
        const sa = na?.natural_rule.trim() ? (na.status === "pending" ? 2 : 1) : 0;
        const sb = nb?.natural_rule.trim() ? (nb.status === "pending" ? 2 : 1) : 0;
        if (sa !== sb) return sb - sa;
        if (a.has_system_rule !== b.has_system_rule) return a.has_system_rule ? 1 : -1;
        return String(a.item_id).localeCompare(String(b.item_id), "zh-CN");
      });
  }, [tab, catalog, notes, statusFilter, rarityFilter, search]);

  const visibleCustom = useMemo(() => {
    const tokens = search.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return customRules.filter((cr) => {
      const hasText = Boolean(cr.natural_rule.trim());
      if (statusFilter === "pending" && cr.status !== "pending") return false;
      if (statusFilter === "applied" && cr.status !== "applied") return false;
      if (statusFilter === "noted" && !hasText) return false;
      if (tokens.length > 0) {
        const hay = `${cr.scope} ${cr.title} ${cr.natural_rule}`.toLowerCase();
        if (!tokens.every((t) => hay.includes(t))) return false;
      }
      return true;
    });
  }, [customRules, statusFilter, search]);

  return (
    <div className="space-y-3">
      <div
        className="px-3 py-2 rounded-lg text-[11.5px] flex items-center justify-between gap-3 flex-wrap"
        style={{ background: "var(--warn-soft)", border: "1px solid var(--warn)", color: "var(--text)" }}
      >
        <span>
          <strong className="text-warn mr-1.5">[非运行时草稿]</strong>
          保存至 <code className="font-mono-code">data/user_special_rule_notes.json</code> 的自然语言笔记，供后续转译写入 YAML 规则库。
        </span>
        <div className="flex items-center gap-2">
          <span className="text-[11px] text-fg-2">自动保存</span>
          <Switch checked={autosave} onChange={onToggleAutosave} label="自动保存笔记" />
          <Button variant="secondary" size="sm" icon={<FileText className="w-3 h-3" />} onClick={() => void openExportMd()}>
            预览待改清单
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-3 md:grid-cols-6 gap-2">
        {[
          { label: "图鉴总条目", val: stats.total, color: "var(--text)", filter: "all" as StatusFilter },
          { label: "已写自然语言", val: stats.noted, color: "var(--info)", filter: "noted" as StatusFilter },
          { label: "待 AI 同步", val: stats.pending, color: "var(--warn)", filter: "pending" as StatusFilter },
          { label: "已落实规则", val: stats.applied, color: "var(--ok)", filter: "applied" as StatusFilter },
          { label: "暂无 YAML", val: stats.nosys, color: "var(--danger)", filter: "no_sys" as StatusFilter },
          { label: "自由补充", val: stats.custom, color: "var(--accent)", filter: null },
        ].map((s) => (
          <button
            key={s.label}
            type="button"
            onClick={() => {
              if (s.filter === null) setTab("custom");
              else {
                setStatusFilter(s.filter);
                if (tab === "custom" && s.filter === "no_sys") setTab("strategy");
              }
            }}
            className="surface-card px-3 py-2 text-left hover:border-[var(--accent-line)] cursor-pointer transition-colors"
          >
            <div className="text-[11px] text-fg-3">{s.label}</div>
            <div className="text-[18px] font-bold font-mono-code num mt-0.5" style={{ color: s.color }}>
              {s.val}
            </div>
          </button>
        ))}
      </div>

      <Panel
        title="特殊规则自然语言笔记"
        meta={tab === "custom" ? `显示 ${visibleCustom.length} / ${customRules.length}` : `显示 ${visibleCatalog.length} / ${(catalog[tab] || []).length}`}
        actions={
          <Segmented<RuleTab>
            value={tab}
            onChange={setTab}
            ariaLabel="特殊规则分类"
            options={[
              ["halo", `光环 (${catalog.halo.length}${stats.pendingByTab.halo ? ` · ${stats.pendingByTab.halo}` : ""})`],
              ["environment", `环境 (${catalog.environment.length})`],
              ["strategy", `策略 (${catalog.strategy.length})`],
              ["partner", `伙伴 (${catalog.partner.length})`],
              ["custom", `自由规则 (${customRules.length})`],
            ]}
          />
        }
      >
        <div className="space-y-2 mb-3">
          <div className="flex flex-wrap items-center gap-2">
            <label className="field flex items-center gap-1.5 w-60">
              <Search className="w-3 h-3 text-fg-3 shrink-0" />
              <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="搜索名称 / 官方效果 / 规则…" className="w-full bg-transparent outline-none text-[12px]" />
            </label>
            <div className="flex gap-1 flex-wrap">
              {(
                [
                  ["all", "全部"],
                  ["noted", "已填写"],
                  ["pending", "待同步"],
                  ["applied", "已落实"],
                  ["unnoted", "未填写"],
                  ["no_sys", "暂无系统规则"],
                ] as const
              ).map(([k, label]) => (
                <Button key={k} size="sm" pressed={statusFilter === k} onClick={() => setStatusFilter(k)}>
                  {label}
                </Button>
              ))}
            </div>
            {tab === "strategy" && (
              <div className="flex gap-1">
                {["", "棱彩", "金色", "银色"].map((r) => (
                  <Button key={r || "all"} size="sm" pressed={rarityFilter === r} onClick={() => setRarityFilter(r)}>
                    {r || "全品质"}
                  </Button>
                ))}
              </div>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-1 pt-2 border-t border-line">
            <span className="text-[11px] text-fg-3 mr-1">快捷短语：</span>
            {QUICK_PHRASES.map(([label, phrase]) => (
              <Button key={label} size="sm" variant="ghost" className="border border-line" onClick={() => insertPhrase(phrase)}>
                {label}
              </Button>
            ))}
          </div>
        </div>

        {tab === "custom" && (
          <div className="card-inset p-3 mb-3 space-y-2">
            <div className="flex flex-wrap gap-2">
              <select value={customScope} onChange={(e) => setCustomScope(e.target.value)} className="field w-32">
                {CUSTOM_SCOPES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <input value={customTitle} onChange={(e) => setCustomTitle(e.target.value)} placeholder="自由规则标题…" className="field flex-1 min-w-[200px]" />
              <select value={customPriority} onChange={(e) => setCustomPriority(e.target.value as "high" | "medium" | "low")} className="field w-28">
                <option value="high">高优先级</option>
                <option value="medium">中优先级</option>
                <option value="low">低优先级</option>
              </select>
              <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addCustomRule}>
                添加到列表
              </Button>
            </div>
            <textarea
              rows={2}
              value={customDesc}
              onFocus={() => {
                lastTargetRef.current = { kind: "new_custom" };
              }}
              onChange={(e) => setCustomDesc(e.target.value)}
              placeholder="用自然语言写清楚触发条件、想让程序做什么、不能做什么…"
              className="w-full rounded-md px-2.5 py-1.5 text-[12px] outline-none resize-y"
              style={{ background: "var(--card)", border: "1px solid var(--border)", color: "var(--text)" }}
            />
          </div>
        )}

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-2.5 max-h-[480px] overflow-y-auto pr-1">
          {tab === "custom" ? (
            visibleCustom.length === 0 ? (
              <div className="col-span-full">
                <EmptyState title="暂无自由补充规则" hint="在上方表单填写并添加即可" />
              </div>
            ) : (
              visibleCustom.map((cr) => (
                <div key={cr.id} className="card-inset p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="chip chip-accent">{cr.scope}</span>
                      <span className="font-semibold text-[13px] text-fg truncate">{cr.title}</span>
                    </div>
                    <Button
                      variant="danger"
                      size="sm"
                      icon={<Trash2 className="w-3 h-3" />}
                      onClick={() => onChange({ ...data, custom_rules: customRules.filter((x) => x.id !== cr.id) })}
                    >
                      删除
                    </Button>
                  </div>
                  <textarea
                    rows={3}
                    value={cr.natural_rule}
                    onFocus={() => {
                      lastTargetRef.current = { kind: "custom", id: cr.id };
                    }}
                    onChange={(e) => updateCustom(cr.id, { natural_rule: e.target.value })}
                    className="w-full rounded-md px-2.5 py-1.5 text-[12px] outline-none resize-y"
                    style={{ background: "var(--card)", border: "1px solid var(--border)", color: "var(--text)" }}
                  />
                  <div className="flex items-center gap-2">
                    <select value={cr.status} onChange={(e) => updateCustom(cr.id, { status: e.target.value as CustomSpecialRule["status"] })} className="field h-7">
                      <option value="pending">待 AI 同步</option>
                      <option value="applied">已落实</option>
                      <option value="ignored">暂忽略</option>
                    </select>
                    <select value={cr.priority} onChange={(e) => updateCustom(cr.id, { priority: e.target.value as CustomSpecialRule["priority"] })} className="field h-7">
                      <option value="high">高优先级</option>
                      <option value="medium">中优先级</option>
                      <option value="low">低优先级</option>
                    </select>
                  </div>
                </div>
              ))
            )
          ) : visibleCatalog.length === 0 ? (
            <div className="col-span-full">
              <EmptyState title="没有匹配的条目" hint="调整搜索词或筛选状态试试" />
            </div>
          ) : (
            visibleCatalog.slice(0, 120).map((item) => {
              const key = noteKey(item.category, item.item_id);
              const n = notes[key];
              const nlText = n?.natural_rule || "";
              const st = n?.status || "pending";
              const prio = n?.priority || "medium";
              return (
                <div
                  key={key}
                  className="card-inset p-3 space-y-2"
                  style={
                    nlText.trim()
                      ? { borderColor: st === "pending" ? "var(--warn)" : st === "applied" ? "var(--ok)" : "var(--border)" }
                      : undefined
                  }
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <span className="font-semibold text-[13px] text-fg">{item.title}</span>
                      <span className="ml-1.5 text-[10.5px] font-mono-code text-fg-3">{item.item_id}</span>
                    </div>
                    <div className="flex flex-wrap gap-1 shrink-0">
                      {item.rarity && <span className="chip chip-accent">{item.rarity}</span>}
                      {item.tier && <span className="chip">{item.tier}</span>}
                      <span
                        className="px-1.5 py-0.5 rounded text-[10px]"
                        style={{
                          background: item.has_system_rule ? "var(--ok-soft)" : "var(--danger-soft)",
                          color: item.has_system_rule ? "var(--ok)" : "var(--danger)",
                        }}
                      >
                        {item.has_system_rule ? "已有规则" : "暂无规则"}
                      </span>
                    </div>
                  </div>
                  <div className="text-[11.5px] text-fg-2 bg-[var(--card)] border border-line rounded px-2.5 py-1.5 whitespace-pre-wrap">
                    {item.official_description || "（官方图鉴暂无描述）"}
                  </div>
                  {item.has_system_rule && (
                    <details className="text-[11px] text-fg-3">
                      <summary className="cursor-pointer text-info">查看当前已生效系统规则</summary>
                      {item.system_notes && <div className="mt-1 text-fg-2">{item.system_notes}</div>}
                      {item.system_summary && (
                        <pre className="mt-1 p-2 rounded bg-[var(--bg)] font-mono-code text-[10.5px] overflow-x-auto">{item.system_summary}</pre>
                      )}
                    </details>
                  )}
                  <textarea
                    rows={2}
                    value={nlText}
                    onFocus={() => {
                      lastTargetRef.current = { kind: "item", item };
                    }}
                    onChange={(e) => upsertNote(item, { natural_rule: e.target.value, status: st, priority: prio })}
                    placeholder="填写你的自然语言打法要求…"
                    className="w-full rounded-md px-2.5 py-1.5 text-[12px] outline-none resize-y"
                    style={{ background: "var(--card)", border: "1px solid var(--border)", color: "var(--text)" }}
                  />
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <select
                        value={st}
                        onChange={(e) => upsertNote(item, { natural_rule: nlText, status: e.target.value as SpecialRuleNote["status"], priority: prio })}
                        className="field h-7"
                      >
                        <option value="pending">待 AI 同步</option>
                        <option value="applied">已落实</option>
                        <option value="ignored">暂忽略</option>
                      </select>
                      <select
                        value={prio}
                        onChange={(e) => upsertNote(item, { natural_rule: nlText, status: st, priority: e.target.value as SpecialRuleNote["priority"] })}
                        className="field h-7"
                      >
                        <option value="high">优先级：高</option>
                        <option value="medium">优先级：中</option>
                        <option value="low">优先级：低</option>
                      </select>
                    </div>
                    {nlText && (
                      <Button variant="danger" size="sm" onClick={() => upsertNote(item, { natural_rule: "", status: "pending", priority: prio })}>
                        清空
                      </Button>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </Panel>

      {mdModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ background: "rgba(0,0,0,0.65)" }}
          onClick={() => setMdModalOpen(false)}
        >
          <div className="surface-card w-full max-w-3xl max-h-[80vh] flex flex-col overflow-hidden" onClick={(e) => e.stopPropagation()}>
            <div className="px-4 py-3 border-b border-line flex items-center justify-between">
              <div className="font-semibold text-[14px] text-fg">待 AI 同步的自然语言规则清单</div>
              <Button size="sm" icon={<X className="w-3.5 h-3.5" />} onClick={() => setMdModalOpen(false)} />
            </div>
            <div className="p-4 overflow-y-auto flex-1">
              <pre className="p-3 rounded-md bg-[var(--inset)] border border-line font-mono-code text-[11.5px] text-fg whitespace-pre-wrap">{mdContent}</pre>
            </div>
            <div className="px-4 py-2.5 border-t border-line flex justify-end gap-2">
              <Button
                variant="primary"
                size="sm"
                icon={<Copy className="w-3.5 h-3.5" />}
                onClick={() => {
                  void navigator.clipboard
                    .writeText(mdContent)
                    .then(() => onNotify("已复制 Markdown 清单到剪贴板"))
                    .catch(() => onNotify("复制失败，请手动选中复制"));
                }}
              >
                一键复制 Markdown
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
