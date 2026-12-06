import { useMemo, useState } from "react";
import { Plus, Search, Trash2, X } from "lucide-react";
import { Button, EmptyState, Panel, Segmented } from "../../components/ui";
import type {
  AliasesConfig,
  PartnerVariantEntry,
  PartnersConfig,
  StagesConfig,
  StudioBootstrap,
} from "../../types/studio";

const splitCsv = (raw: string): string[] =>
  raw
    .split(/[,，]/)
    .map((s) => s.trim())
    .filter(Boolean);

// ==================== 1. 模板库别名映射 ====================
interface AliasesProps {
  bootstrap: StudioBootstrap;
  config: AliasesConfig;
  onChange: (next: AliasesConfig) => void;
  onNotify: (msg: string) => void;
}

type AliasFilterType = "characters" | "equipment" | "special";

export function AliasesEditor({ bootstrap, config, onChange, onNotify }: AliasesProps) {
  const [filterType, setFilterType] = useState<AliasFilterType>("characters");
  const [search, setSearch] = useState("");
  const [onlyMissing, setOnlyMissing] = useState(false);
  const [draftInputs, setDraftInputs] = useState<Record<string, string>>({});
  const [customAlias, setCustomAlias] = useState("");
  const [customTarget, setCustomTarget] = useState("");

  const flat = config.alias_to_canonical || {};
  const gallery = bootstrap.gallery_files || { characters: [], characters_low: [], items: [] };

  const { rev, gallerySet, rows, charCovered, eqCovered } = useMemo(() => {
    const revMap: Record<string, string[]> = {};
    Object.entries(flat).forEach(([alias, canonical]) => {
      (revMap[canonical] = revMap[canonical] || []).push(alias);
    });
    Object.values(revMap).forEach((arr) => arr.sort());

    const gSet = new Set(
      [...(gallery.characters || []), ...(gallery.characters_low || []), ...(gallery.items || [])].map((s) =>
        s.replace(/(_v\d+|_\d+)$/i, "").toLowerCase(),
      ),
    );
    const charNames = new Set((bootstrap.characters || []).map((c) => c.name));
    const eqNames = new Set((bootstrap.equipment || []).map((e) => e.name));

    let list: Array<{ name: string; meta: string; aliases: string[] }>;
    if (filterType === "characters") {
      list = (bootstrap.characters || []).map((c) => ({
        name: c.name,
        meta: `${c.cost}费 · ${c.position || "-"}`,
        aliases: revMap[c.name] || [],
      }));
    } else if (filterType === "equipment") {
      list = (bootstrap.equipment || []).map((e) => ({
        name: e.name,
        meta: e.category || "装备",
        aliases: revMap[e.name] || [],
      }));
    } else {
      const specials = new Set(["空", "金币"]);
      Object.values(flat).forEach((cn) => {
        if (!charNames.has(cn) && !eqNames.has(cn)) specials.add(cn);
      });
      list = Array.from(specials)
        .sort()
        .map((cn) => ({ name: cn, meta: "系统/特殊标记", aliases: revMap[cn] || [] }));
    }

    const q = search.trim().toLowerCase();
    const filtered = list.filter((r) => {
      if (onlyMissing && r.aliases.length > 0) return false;
      if (!q) return true;
      return r.name.toLowerCase().includes(q) || r.aliases.some((x) => x.toLowerCase().includes(q));
    });

    return {
      rev: revMap,
      gallerySet: gSet,
      rows: filtered,
      charCovered: (bootstrap.characters || []).filter((c) => (revMap[c.name] || []).length > 0).length,
      eqCovered: (bootstrap.equipment || []).filter((e) => (revMap[e.name] || []).length > 0).length,
    };
  }, [bootstrap, flat, filterType, search, onlyMissing, gallery]);

  const addAlias = (canonical: string, rawAlias: string) => {
    const alias = rawAlias.trim();
    const target = canonical.trim();
    if (!alias || !target) return;
    const lower = alias.toLowerCase();
    for (const [k, v] of Object.entries(flat)) {
      if (k.toLowerCase() === lower && v !== target) {
        onNotify(`别名冲突：「${alias}」已被「${v}」占用`);
        return;
      }
    }
    onChange({ alias_to_canonical: { ...flat, [alias]: target } });
    setDraftInputs((prev) => ({ ...prev, [target]: "" }));
  };

  const removeAlias = (alias: string) => {
    const next = { ...flat };
    delete next[alias];
    onChange({ alias_to_canonical: next });
  };

  void rev;

  return (
    <div className="space-y-3">
      <Panel
        title="模板文件名映射总览"
        meta={`角色 ${charCovered}/${bootstrap.characters.length} · 装备 ${eqCovered}/${bootstrap.equipment.length} · 总映射 ${Object.keys(flat).length} 条`}
        actions={
          <div className="flex items-center gap-1.5 text-[11px]">
            <span className="chip">商店图 {gallery.characters.length}</span>
            <span className="chip">场上图 {gallery.characters_low.length}</span>
            <span className="chip">装备图 {gallery.items.length}</span>
          </div>
        }
      >
        <div className="flex flex-wrap items-center gap-2 mb-3">
          <Segmented<AliasFilterType>
            value={filterType}
            onChange={setFilterType}
            ariaLabel="别名分类"
            options={[
              ["characters", `角色 (${bootstrap.characters.length})`],
              ["equipment", `装备 (${bootstrap.equipment.length})`],
              ["special", "特殊标记"],
            ]}
          />
          <label className="field flex items-center gap-1.5 w-52">
            <Search className="w-3 h-3 text-fg-3 shrink-0" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="搜索中文名或英文别名…"
              className="w-full bg-transparent outline-none text-[12px]"
            />
          </label>
          <label className="inline-flex items-center gap-1.5 text-[12px] text-fg-2 cursor-pointer select-none">
            <input type="checkbox" checked={onlyMissing} onChange={(e) => setOnlyMissing(e.target.checked)} className="accent-[var(--accent)]" />
            仅看未配置
          </label>
          <div className="flex items-center gap-1.5 ml-auto">
            <input
              value={customAlias}
              onChange={(e) => setCustomAlias(e.target.value)}
              placeholder="自定义别名（如 empty6）"
              className="field font-mono-code w-36"
            />
            <input
              value={customTarget}
              onChange={(e) => setCustomTarget(e.target.value)}
              placeholder="标准名（如 空 / 金币）"
              className="field w-36"
            />
            <Button
              variant="secondary"
              size="sm"
              icon={<Plus className="w-3 h-3" />}
              onClick={() => {
                if (!customAlias.trim() || !customTarget.trim()) {
                  onNotify("请输入自定义别名与标准名称");
                  return;
                }
                addAlias(customTarget, customAlias);
                setCustomAlias("");
                setCustomTarget("");
              }}
            >
              新增映射
            </Button>
          </div>
        </div>

        <div className="max-h-[520px] overflow-y-auto border border-line rounded-md">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
              <tr className="border-b border-line text-[11px] text-fg-3">
                <th className="py-2 px-3 w-44 font-medium">标准名称</th>
                <th className="py-2 px-3 w-32 font-medium">分类 / 费用</th>
                <th className="py-2 px-3 font-medium">已绑定模板别名（绿色=图库已有匹配文件）</th>
                <th className="py-2 px-3 w-56 font-medium">快速添加别名</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-8 text-center text-fg-3">
                    没有匹配的条目
                  </td>
                </tr>
              ) : (
                rows.map((r) => (
                  <tr key={r.name} className="hover:bg-[var(--hover)]">
                    <td className="py-2 px-3 font-medium text-fg">{r.name}</td>
                    <td className="py-2 px-3 text-fg-3">{r.meta}</td>
                    <td className="py-2 px-3">
                      <div className="flex flex-wrap gap-1.5">
                        {r.aliases.length === 0 ? (
                          <span className="text-[11px] text-fg-4">尚未配置</span>
                        ) : (
                          r.aliases.map((x) => {
                            const hit = gallerySet.has(x.toLowerCase());
                            return (
                              <span
                                key={x}
                                title={hit ? "图库中已检测到匹配前缀的图片" : "图库中暂未检测到该前缀图片"}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono-code"
                                style={{
                                  background: hit ? "var(--ok-soft)" : "var(--inset)",
                                  color: hit ? "var(--ok)" : "var(--text-2)",
                                  border: `1px solid ${hit ? "var(--ok)" : "var(--border)"}`,
                                }}
                              >
                                {x}
                                <button
                                  type="button"
                                  onClick={() => removeAlias(x)}
                                  className="hover:text-danger ml-0.5 cursor-pointer"
                                  aria-label={`删除别名 ${x}`}
                                >
                                  <X className="w-3 h-3" />
                                </button>
                              </span>
                            );
                          })
                        )}
                      </div>
                    </td>
                    <td className="py-2 px-3">
                      <div className="flex gap-1.5">
                        <input
                          type="text"
                          value={draftInputs[r.name] ?? ""}
                          onChange={(e) => setDraftInputs((prev) => ({ ...prev, [r.name]: e.target.value }))}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") addAlias(r.name, draftInputs[r.name] ?? "");
                          }}
                          placeholder="如 dht / fgp"
                          className="field font-mono-code flex-1 min-w-0"
                        />
                        <Button variant="secondary" size="sm" onClick={() => addAlias(r.name, draftInputs[r.name] ?? "")}>
                          添加
                        </Button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

// ==================== 2. 奇遇伙伴与高费留牌 ====================
interface PartnersProps {
  config: PartnersConfig;
  allCharacterNames: string[];
  onChange: (next: PartnersConfig) => void;
  onNotify: (msg: string) => void;
}

const PROFILES = ["economy", "reroll", "combat", "equipment", "balanced"] as const;

export function PartnersEditor({ config, allCharacterNames, onChange, onNotify }: PartnersProps) {
  const [newVid, setNewVid] = useState("");
  const [newHcsr, setNewHcsr] = useState("");
  const byVid = config.partner_variants?.by_variant_id || {};
  const hcsr = config.high_cost_support_roles || [];

  const patchVariant = (vid: string, patch: Partial<PartnerVariantEntry>) => {
    onChange({
      ...config,
      partner_variants: {
        ...config.partner_variants,
        by_variant_id: { ...byVid, [vid]: { ...byVid[vid], ...patch } },
      },
    });
  };

  const addVariant = () => {
    const key = newVid.trim();
    if (!key) {
      onNotify("请输入唯一变体编号（如 feifeihu_1）");
      return;
    }
    if (byVid[key]) {
      onNotify("该变体编号已存在");
      return;
    }
    onChange({
      ...config,
      partner_variants: {
        ...config.partner_variants,
        by_variant_id: {
          ...byVid,
          [key]: { partner_name: "", display_label: key, effect_keywords: [], decision_profile: "economy", notes: "" },
        },
      },
    });
    setNewVid("");
  };

  const removeVariant = (vid: string) => {
    const next = { ...byVid };
    delete next[vid];
    onChange({
      ...config,
      partner_variants: { ...config.partner_variants, by_variant_id: next },
    });
  };

  const addHcsr = () => {
    const clean = newHcsr.trim();
    if (!clean || hcsr.includes(clean)) return;
    onChange({ ...config, high_cost_support_roles: [...hcsr, clean] });
    setNewHcsr("");
  };

  const removeHcsr = (role: string) => {
    onChange({ ...config, high_cost_support_roles: hcsr.filter((r) => r !== role) });
  };

  const entries = Object.entries(byVid);

  return (
    <div className="space-y-3">
      <Panel
        title="奇遇伙伴变体表"
        meta={`共 ${entries.length} 条`}
        actions={
          <div className="flex items-center gap-1.5">
            <input
              value={newVid}
              onChange={(e) => setNewVid(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") addVariant();
              }}
              placeholder="新变体编号（如 feifeihu_1）"
              className="field font-mono-code w-44"
            />
            <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addVariant}>
              新增变体
            </Button>
          </div>
        }
      >
        {entries.length === 0 ? (
          <EmptyState title="暂无奇遇伙伴变体" hint="在右上角输入变体编号即可新增" />
        ) : (
          <div className="max-h-[420px] overflow-y-auto border border-line rounded-md">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
                <tr className="border-b border-line text-[11px] text-fg-3">
                  <th className="py-2 px-2.5 w-32 font-medium">变体编号</th>
                  <th className="py-2 px-2.5 w-32 font-medium">
                    伙伴名称 <span className="text-danger">*</span>
                  </th>
                  <th className="py-2 px-2.5 w-32 font-medium">展示标签</th>
                  <th className="py-2 px-2.5 font-medium">效果识别关键词（逗号分隔）</th>
                  <th className="py-2 px-2.5 w-28 font-medium">策略倾向</th>
                  <th className="py-2 px-2.5 w-16 text-right font-medium">操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {entries.map(([vid, item]) => {
                  const missingName = !String(item.partner_name || "").trim();
                  return (
                    <tr key={vid} className="hover:bg-[var(--hover)]">
                      <td className="py-2 px-2.5 font-mono-code text-[11px] text-accent">{vid}</td>
                      <td className="py-2 px-2.5">
                        <input
                          value={item.partner_name || ""}
                          onChange={(e) => patchVariant(vid, { partner_name: e.target.value })}
                          placeholder="必填：伙伴名称"
                          className="field w-full"
                          style={missingName ? { borderColor: "var(--danger)" } : undefined}
                        />
                      </td>
                      <td className="py-2 px-2.5">
                        <input
                          value={item.display_label || ""}
                          onChange={(e) => patchVariant(vid, { display_label: e.target.value })}
                          className="field w-full"
                        />
                      </td>
                      <td className="py-2 px-2.5">
                        <input
                          value={(item.effect_keywords || []).join(", ")}
                          onChange={(e) => patchVariant(vid, { effect_keywords: splitCsv(e.target.value) })}
                          placeholder="如：绯绯狐, 利息上限, 60"
                          className="field w-full"
                        />
                      </td>
                      <td className="py-2 px-2.5">
                        <select
                          value={item.decision_profile || "balanced"}
                          onChange={(e) => patchVariant(vid, { decision_profile: e.target.value })}
                          className="field w-full"
                        >
                          {PROFILES.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td className="py-2 px-2.5 text-right">
                        <Button variant="danger" size="sm" icon={<Trash2 className="w-3 h-3" />} onClick={() => removeVariant(vid)} aria-label={`删除 ${vid}`} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="赛季默认高费辅助留牌名单（season_rules.yaml）"
        meta={`共 ${hcsr.length} 名 · 桌面端「策略」页个人偏好会覆盖此处默认名单`}
      >
        <div className="flex flex-wrap gap-1.5 mb-3">
          {hcsr.length === 0 ? (
            <span className="text-[11px] text-fg-3">暂未配置</span>
          ) : (
            hcsr.map((role) => (
              <span key={role} className="chip">
                {role}
                <button type="button" onClick={() => removeHcsr(role)} className="hover:text-danger ml-0.5 cursor-pointer" aria-label={`移除 ${role}`}>
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))
          )}
        </div>
        <div className="flex gap-2">
          <input
            value={newHcsr}
            list="studio-dl-partners-chars"
            onChange={(e) => setNewHcsr(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") addHcsr();
            }}
            placeholder="选择或输入角色名…"
            className="field w-56"
          />
          <Button variant="secondary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addHcsr}>
            添加留牌角色
          </Button>
        </div>
        <datalist id="studio-dl-partners-chars">
          {allCharacterNames.map((n) => (
            <option key={n} value={n} />
          ))}
        </datalist>
      </Panel>
    </div>
  );
}

// ==================== 3. 阶段节点调度 ====================
interface StagesProps {
  config: StagesConfig;
  onChange: (next: StagesConfig) => void;
}

type StageBrush = "supply_stages" | "boss_stages" | "encounter_stages";

export function StagesEditor({ config, onChange }: StagesProps) {
  const [brush, setBrush] = useState<StageBrush>("supply_stages");
  const sets = {
    supply_stages: new Set(config.supply_stages || []),
    boss_stages: new Set(config.boss_stages || []),
    encounter_stages: new Set(config.encounter_stages || []),
  };

  const toggleStage = (code: string) => {
    const arr = [...(config[brush] || [])];
    const idx = arr.indexOf(code);
    if (idx >= 0) arr.splice(idx, 1);
    else arr.push(code);
    onChange({ ...config, [brush]: arr });
  };

  return (
    <Panel
      title="回合节点画笔"
      meta="先选画笔类型，再点击对应回合格子即可开关"
      actions={
        <Segmented<StageBrush>
          value={brush}
          onChange={setBrush}
          ariaLabel="节点画笔类型"
          options={[
            ["supply_stages", "补给节点"],
            ["boss_stages", "首领节点"],
            ["encounter_stages", "遭遇节点"],
          ]}
        />
      }
    >
      <div className="space-y-4">
        {[1, 2, 3].map((plane) => {
          const nodeCount = plane === 1 ? 9 : 7;
          return (
            <div key={plane}>
              <div className="text-[11px] text-fg-3 font-medium mb-1.5">
                第 {plane} 位面（{plane}-1 ~ {plane}-{nodeCount}，共 {nodeCount} 个节点）
              </div>
              <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${nodeCount}, minmax(0, 1fr))` }}>
                {Array.from({ length: nodeCount }, (_, idx) => {
                  const code = `${plane}-${idx + 1}`;
                  const isSupply = sets.supply_stages.has(code);
                  const isBoss = sets.boss_stages.has(code);
                  const isEncounter = sets.encounter_stages.has(code);
                  const active = sets[brush].has(code);
                  return (
                    <button
                      key={code}
                      type="button"
                      onClick={() => toggleStage(code)}
                      className="card-inset p-2 text-left transition-colors hover:border-[var(--accent-line)] cursor-pointer min-h-[64px] flex flex-col justify-between"
                      style={active ? { borderColor: "var(--accent-line)", background: "var(--accent-soft)" } : undefined}
                    >
                      <div className="font-mono-code font-semibold text-[12px] text-fg">{code}</div>
                      <div className="flex flex-wrap gap-1 mt-1">
                        {isSupply && (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-medium" style={{ background: "var(--ok-soft)", color: "var(--ok)" }}>
                            补给
                          </span>
                        )}
                        {isBoss && (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-medium" style={{ background: "var(--danger-soft)", color: "var(--danger)" }}>
                            首领
                          </span>
                        )}
                        {isEncounter && (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-medium" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>
                            遭遇
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}
