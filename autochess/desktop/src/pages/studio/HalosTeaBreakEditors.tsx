import { useMemo, useState } from "react";
import { Plus, Search, Trash2 } from "lucide-react";
import { Button, Panel } from "../../components/ui";
import type { HaloEntry, HalosConfig, TeaBreakConfig, TeaBreakEntry } from "../../types/studio";

const splitCsv = (raw: string): string[] =>
  raw
    .split(/[,，]/)
    .map((s) => s.trim())
    .filter(Boolean);

const toNum = (raw: string, fallback: number): number => {
  if (!raw.trim() || Number.isNaN(Number(raw))) return fallback;
  return Number(raw);
};

// ==================== 4. 主角光环权重 ====================
interface HalosProps {
  config: HalosConfig;
  allCharacterNames: string[];
  allBondNames: string[];
  onChange: (next: HalosConfig) => void;
  onNotify: (msg: string) => void;
}

export function HalosEditor({ config, allCharacterNames, allBondNames, onChange, onNotify }: HalosProps) {
  const [search, setSearch] = useState("");
  const [newTitle, setNewTitle] = useState("");
  const byTitle = config.by_title || {};

  const entries = useMemo(() => {
    const q = search.trim().toLowerCase();
    return Object.entries(byTitle).filter(([title, item]) => {
      if (!q) return true;
      return (
        title.toLowerCase().includes(q) ||
        String(item.description || "").toLowerCase().includes(q) ||
        String(item.notes || "").toLowerCase().includes(q) ||
        (item.suitable_roles || []).join(",").toLowerCase().includes(q) ||
        (item.suitable_bonds || []).join(",").toLowerCase().includes(q)
      );
    });
  }, [byTitle, search]);

  const patchHalo = (title: string, patch: Partial<HaloEntry>) => {
    onChange({ ...config, by_title: { ...byTitle, [title]: { ...byTitle[title], ...patch } } });
  };

  const addHalo = () => {
    const k = newTitle.trim();
    if (!k) {
      onNotify("请输入主角光环完整名称");
      return;
    }
    if (byTitle[k]) {
      onNotify("该光环已存在");
      return;
    }
    onChange({
      ...config,
      by_title: {
        ...byTitle,
        [k]: {
          halo_id: `halo_${Object.keys(byTitle).length + 1}`,
          tier: "T1",
          weight: 82,
          suitable_roles: [],
          suitable_bonds: [],
          description: "",
          notes: "",
        },
      },
    });
    setNewTitle("");
  };

  const deleteHalo = (title: string) => {
    const next = { ...byTitle };
    delete next[title];
    onChange({ ...config, by_title: next });
  };

  return (
    <Panel
      title="主角光环评分库"
      meta={`显示 ${entries.length} / ${Object.keys(byTitle).length} 条 · 达标即直选，否则优先刷新`}
      actions={
        <div className="flex items-center gap-2 flex-wrap">
          <label className="field flex items-center gap-1.5 w-48">
            <Search className="w-3 h-3 text-fg-3 shrink-0" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="搜索光环/描述/适配…"
              className="w-full bg-transparent outline-none text-[12px]"
            />
          </label>
          <span className="text-[11px] text-fg-3">停止刷新阈值</span>
          <input
            type="number"
            min={0}
            max={100}
            step={1}
            value={config.default_satisfactory_weight ?? 80}
            onChange={(e) => onChange({ ...config, default_satisfactory_weight: toNum(e.target.value, 80) })}
            className="field w-16 text-center font-mono-code num"
          />
          <input
            value={newTitle}
            onChange={(e) => setNewTitle(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") addHalo();
            }}
            placeholder="新增光环名称…"
            className="field w-36"
          />
          <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addHalo}>
            新增
          </Button>
        </div>
      }
    >
      <div className="max-h-[560px] overflow-y-auto border border-line rounded-md">
        <table className="w-full text-left border-collapse text-[12px]">
          <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
            <tr className="border-b border-line text-[11px] text-fg-3">
              <th className="py-2 px-2.5 w-32 font-medium">光环标题</th>
              <th className="py-2 px-2.5 min-w-[240px] font-medium">效果描述</th>
              <th className="py-2 px-2.5 w-20 font-medium">梯度</th>
              <th className="py-2 px-2.5 w-24 font-medium">权重(0-100)</th>
              <th className="py-2 px-2.5 w-40 font-medium">适配角色</th>
              <th className="py-2 px-2.5 w-36 font-medium">适配羁绊</th>
              <th className="py-2 px-2.5 w-14 text-right font-medium">操作</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {entries.length === 0 ? (
              <tr>
                <td colSpan={7} className="py-8 text-center text-fg-3">
                  暂无匹配的主角光环条目
                </td>
              </tr>
            ) : (
              entries.map(([title, item]) => (
                <tr key={title} className="hover:bg-[var(--hover)] align-top">
                  <td className="py-2 px-2.5">
                    <div className="font-medium text-fg">{title}</div>
                    {item.notes && <div className="text-[11px] text-fg-3 mt-0.5">{item.notes}</div>}
                  </td>
                  <td className="py-2 px-2.5">
                    <textarea
                      rows={2}
                      value={item.description || ""}
                      onChange={(e) => patchHalo(title, { description: e.target.value })}
                      placeholder="光环效果描述"
                      className="w-full rounded-md px-2 py-1 text-[12px] leading-snug outline-none resize-y"
                      style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text)" }}
                    />
                  </td>
                  <td className="py-2 px-2.5">
                    <select value={item.tier || "T1"} onChange={(e) => patchHalo(title, { tier: e.target.value })} className="field w-full">
                      {["T0", "T1", "T2", "T3"].map((t) => (
                        <option key={t} value={t}>
                          {t}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="py-2 px-2.5">
                    <input
                      type="number"
                      min={0}
                      max={100}
                      step={1}
                      value={item.weight ?? 80}
                      onChange={(e) => patchHalo(title, { weight: toNum(e.target.value, 0) })}
                      className="field w-20 text-center font-mono-code num"
                    />
                  </td>
                  <td className="py-2 px-2.5">
                    <input
                      list="studio-dl-halo-chars"
                      value={(item.suitable_roles || []).join(", ")}
                      onChange={(e) => patchHalo(title, { suitable_roles: splitCsv(e.target.value) })}
                      className="field w-full"
                    />
                  </td>
                  <td className="py-2 px-2.5">
                    <input
                      list="studio-dl-halo-bonds"
                      value={(item.suitable_bonds || []).join(", ")}
                      onChange={(e) => patchHalo(title, { suitable_bonds: splitCsv(e.target.value) })}
                      className="field w-full"
                    />
                  </td>
                  <td className="py-2 px-2.5 text-right">
                    <Button variant="danger" size="sm" icon={<Trash2 className="w-3 h-3" />} onClick={() => deleteHalo(title)} aria-label={`删除 ${title}`} />
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
      <datalist id="studio-dl-halo-chars">
        {allCharacterNames.map((n) => (
          <option key={n} value={n} />
        ))}
      </datalist>
      <datalist id="studio-dl-halo-bonds">
        {allBondNames.map((n) => (
          <option key={n} value={n} />
        ))}
      </datalist>
    </Panel>
  );
}

// ==================== 5. 幕间茶歇选项权重 ====================
interface TeaBreakProps {
  config: TeaBreakConfig;
  allBondNames: string[];
  onChange: (next: TeaBreakConfig) => void;
  onNotify: (msg: string) => void;
}

export function TeaBreakEditor({ config, allBondNames, onChange, onNotify }: TeaBreakProps) {
  const [search, setSearch] = useState("");
  const [newTitle, setNewTitle] = useState("");
  const byOption = config.by_option || {};

  const entries = useMemo(() => {
    const q = search.trim().toLowerCase();
    return Object.entries(byOption).filter(([title, item]) => {
      if (!q) return true;
      return (
        title.toLowerCase().includes(q) ||
        String(item.partner || "").toLowerCase().includes(q) ||
        String(item.description || "").toLowerCase().includes(q) ||
        String(item.notes || "").toLowerCase().includes(q) ||
        (item.aliases || []).join(",").toLowerCase().includes(q)
      );
    });
  }, [byOption, search]);

  const patchOption = (title: string, updater: (prev: TeaBreakEntry) => TeaBreakEntry) => {
    const cur = byOption[title];
    if (!cur) return;
    onChange({ ...config, by_option: { ...byOption, [title]: updater(cur) } });
  };

  const addOption = () => {
    const k = newTitle.trim();
    if (!k) {
      onNotify("请输入幕间茶歇选项名称或关键词");
      return;
    }
    if (byOption[k]) {
      onNotify("该选项已存在");
      return;
    }
    onChange({
      ...config,
      by_option: {
        ...byOption,
        [k]: {
          weight: 75,
          aliases: [],
          partner: "",
          stage_weights: { "1-": 80, "2-": 75, "3-": 70 },
          state_rules: {
            low_hp_threshold: 50,
            low_hp_bonus: 0,
            high_gold_threshold: 40,
            high_gold_bonus: 0,
            low_gold_threshold: 15,
            low_gold_bonus: 0,
            preferred_bonds: [],
            preferred_bond_bonus: 15,
          },
          description: "",
          notes: "",
        },
      },
    });
    setNewTitle("");
  };

  const deleteOption = (title: string) => {
    const next = { ...byOption };
    delete next[title];
    onChange({ ...config, by_option: next });
  };

  return (
    <div className="space-y-3">
      <Panel title="幕间茶歇全局行为参数" meta="以 TODO_ 开头的示例条目运行时自动跳过">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
          {[
            { label: "返回基准分", value: config.return_base_weight ?? 10, step: 1, key: "return_base_weight" as const },
            { label: "未录入增益默认分", value: config.default_option_weight ?? 50, step: 1, key: "default_option_weight" as const },
            { label: "框内右侧确认比例", value: config.confirm_x_ratio ?? 0.85, step: 0.01, key: "confirm_x_ratio" as const },
            { label: "无按钮兜底帧数", value: config.zero_btn_fallback_frames ?? 3, step: 1, key: "zero_btn_fallback_frames" as const },
          ].map((f) => (
            <div key={f.key} className="card-inset px-2.5 py-2 flex items-center justify-between gap-2">
              <span className="text-[11px] text-fg-2">{f.label}</span>
              <input
                type="number"
                step={f.step}
                value={f.value}
                onChange={(e) => onChange({ ...config, [f.key]: toNum(e.target.value, f.value) })}
                className="field w-20 text-center font-mono-code num"
              />
            </div>
          ))}
        </div>
      </Panel>

      <Panel
        title="幕间茶歇增益选项规则库"
        meta={`显示 ${entries.length} / ${Object.keys(byOption).length} 条`}
        actions={
          <div className="flex items-center gap-2 flex-wrap">
            <label className="field flex items-center gap-1.5 w-48">
              <Search className="w-3 h-3 text-fg-3 shrink-0" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索选项名/伙伴/描述…"
                className="w-full bg-transparent outline-none text-[12px]"
              />
            </label>
            <input
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") addOption();
              }}
              placeholder="新增茶歇选项…"
              className="field w-36"
            />
            <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addOption}>
              新增
            </Button>
          </div>
        }
      >
        <div className="max-h-[480px] overflow-y-auto border border-line rounded-md">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
              <tr className="border-b border-line text-[11px] text-fg-3">
                <th className="py-2 px-2.5 w-36 font-medium">选项标题</th>
                <th className="py-2 px-2 w-24 font-medium">限定伙伴</th>
                <th className="py-2 px-2 w-20 font-medium">基础分</th>
                <th className="py-2 px-2 w-44 font-medium">位面权重 (1-/2-/3-)</th>
                <th className="py-2 px-2 min-w-[240px] font-medium">对局状态动态调权</th>
                <th className="py-2 px-2 min-w-[160px] font-medium">别名 & 备注</th>
                <th className="py-2 px-2 w-12 text-right font-medium">删</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {entries.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-fg-3">
                    暂无匹配的幕间茶歇选项
                  </td>
                </tr>
              ) : (
                entries.map(([title, item]) => {
                  const sw = item.stage_weights || {};
                  const sr = item.state_rules || {};
                  return (
                    <tr key={title} className="hover:bg-[var(--hover)] align-top">
                      <td className="py-2 px-2.5">
                        <div className="font-medium text-fg">{title}</div>
                        {title.startsWith("TODO_") && <div className="text-[10px] text-warn mt-0.5">占位示例（运行时跳过）</div>}
                      </td>
                      <td className="py-2 px-2">
                        <input
                          value={item.partner || ""}
                          onChange={(e) => patchOption(title, (p) => ({ ...p, partner: e.target.value.trim() }))}
                          placeholder="不限"
                          className="field w-full"
                        />
                      </td>
                      <td className="py-2 px-2">
                        <input
                          type="number"
                          value={item.weight ?? 60}
                          onChange={(e) => patchOption(title, (p) => ({ ...p, weight: toNum(e.target.value, 0) }))}
                          className="field w-16 text-center font-mono-code num"
                        />
                      </td>
                      <td className="py-2 px-2">
                        <div className="flex gap-1">
                          {(["1-", "2-", "3-"] as const).map((pk) => (
                            <input
                              key={pk}
                              type="number"
                              placeholder={pk}
                              title={`位面 ${pk}`}
                              value={sw[pk] ?? ""}
                              onChange={(e) => {
                                const raw = e.target.value.trim();
                                patchOption(title, (p) => {
                                  const nextSw = { ...(p.stage_weights || {}) };
                                  if (!raw) delete nextSw[pk];
                                  else nextSw[pk] = Number(raw);
                                  return { ...p, stage_weights: nextSw };
                                });
                              }}
                              className="field w-12 px-1 text-center font-mono-code num"
                            />
                          ))}
                        </div>
                      </td>
                      <td className="py-2 px-2">
                        <div className="space-y-1 text-[11px] text-fg-3">
                          <div className="flex items-center gap-1 flex-wrap">
                            <span>血≤</span>
                            <input
                              type="number"
                              value={sr.low_hp_threshold ?? 50}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, low_hp_threshold: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                            <span>加</span>
                            <input
                              type="number"
                              value={sr.low_hp_bonus ?? 0}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, low_hp_bonus: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                            <span>金≥</span>
                            <input
                              type="number"
                              value={sr.high_gold_threshold ?? 40}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, high_gold_threshold: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                            <span>加</span>
                            <input
                              type="number"
                              value={sr.high_gold_bonus ?? 0}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, high_gold_bonus: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                          </div>
                          <div className="flex items-center gap-1 flex-wrap">
                            <span>金≤</span>
                            <input
                              type="number"
                              value={sr.low_gold_threshold ?? 15}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, low_gold_threshold: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                            <span>加</span>
                            <input
                              type="number"
                              value={sr.low_gold_bonus ?? 0}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, low_gold_bonus: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                            <input
                              list="studio-dl-tb-bonds"
                              placeholder="偏好羁绊…"
                              value={(sr.preferred_bonds || []).join(", ")}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, preferred_bonds: splitCsv(e.target.value) } }))}
                              className="field h-6 flex-1 min-w-[90px] px-1.5"
                            />
                            <span>加</span>
                            <input
                              type="number"
                              value={sr.preferred_bond_bonus ?? 15}
                              onChange={(e) => patchOption(title, (p) => ({ ...p, state_rules: { ...p.state_rules, preferred_bond_bonus: toNum(e.target.value, 0) } }))}
                              className="field h-6 w-12 px-1 text-center font-mono-code num"
                            />
                          </div>
                        </div>
                      </td>
                      <td className="py-2 px-2">
                        <div className="space-y-1">
                          <input
                            placeholder="OCR别名（逗号分隔）"
                            value={(item.aliases || []).join(", ")}
                            onChange={(e) => patchOption(title, (p) => ({ ...p, aliases: splitCsv(e.target.value) }))}
                            className="field h-6 w-full px-1.5"
                          />
                          <input
                            placeholder="效果描述 / 备注"
                            value={item.description || item.notes || ""}
                            onChange={(e) => patchOption(title, (p) => ({ ...p, description: e.target.value, notes: "" }))}
                            className="field h-6 w-full px-1.5"
                          />
                        </div>
                      </td>
                      <td className="py-2 px-2 text-right">
                        <Button variant="danger" size="sm" icon={<Trash2 className="w-3 h-3" />} onClick={() => deleteOption(title)} aria-label={`删除 ${title}`} />
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
        <datalist id="studio-dl-tb-bonds">
          {allBondNames.map((n) => (
            <option key={n} value={n} />
          ))}
        </datalist>
      </Panel>
    </div>
  );
}
