import { useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { Button, EmptyState, Panel, Switch } from "../../components/ui";
import type { DreamweaveConfig, OverrideRule, OverridesConfig, SpecialMultiConfig } from "../../types/studio";

import { CsvInput } from "./CsvInput";

const toNum = (raw: string, fallback: number): number => {
  if (!raw.trim() || Number.isNaN(Number(raw))) return fallback;
  return Number(raw);
};

const toOptNum = (raw: string): number | null => (raw.trim() === "" || Number.isNaN(Number(raw)) ? null : Number(raw));

// ==================== 6. 特殊多选（列车商店）与织梦权重 ====================
interface SpecialMultiProps {
  specialMulti: SpecialMultiConfig;
  dreamweave: DreamweaveConfig;
  allCharacterNames: string[];
  onChangeSpecialMulti: (next: SpecialMultiConfig) => void;
  onChangeDreamweave: (next: DreamweaveConfig) => void;
  onNotify: (msg: string) => void;
}

export function SpecialMultiEditor({
  specialMulti,
  dreamweave,
  allCharacterNames,
  onChangeSpecialMulti,
  onChangeDreamweave,
  onNotify,
}: SpecialMultiProps) {
  const [newTs, setNewTs] = useState("");
  const [newDw, setNewDw] = useState("");
  const tsItems = specialMulti.train_shop?.by_title || {};
  const dwRoles = dreamweave.by_role || {};

  const addTrainItem = () => {
    const k = newTs.trim();
    if (!k) return;
    if (tsItems[k]) {
      onNotify("该商品已存在");
      return;
    }
    onChangeSpecialMulti({
      ...specialMulti,
      train_shop: {
        ...specialMulti.train_shop,
        by_title: { ...tsItems, [k]: { price: 0, weight: 80, aliases: [], description: "", notes: "" } },
      },
    });
    setNewTs("");
  };

  const addDreamRole = () => {
    const k = newDw.trim();
    if (!k) return;
    if (dwRoles[k]) {
      onNotify("该角色已存在");
      return;
    }
    onChangeDreamweave({
      ...dreamweave,
      by_role: { ...dwRoles, [k]: { weight: 85, notes: "" } },
    });
    setNewDw("");
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
      <Panel
        title="列车商店商品表"
        meta="参考价填 0 表示价格不定"
        actions={
          <div className="flex items-center gap-1.5">
            <input
              value={newTs}
              onChange={(e) => setNewTs(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") addTrainItem();
              }}
              placeholder="新增商品名称…"
              className="field w-36"
            />
            <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addTrainItem}>
              新增
            </Button>
          </div>
        }
      >
        <div className="max-h-[360px] overflow-y-auto border border-line rounded-md mb-3">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
              <tr className="border-b border-line text-[11px] text-fg-3">
                <th className="py-2 px-2.5 font-medium">商品名称</th>
                <th className="py-2 px-2 w-24 font-medium">参考价</th>
                <th className="py-2 px-2 w-24 font-medium">权重</th>
                <th className="py-2 px-2 w-12 text-right font-medium">删</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {Object.entries(tsItems).length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-6 text-center text-fg-3">
                    暂无商品
                  </td>
                </tr>
              ) : (
                Object.entries(tsItems).map(([title, it]) => (
                  <tr key={title} className="hover:bg-[var(--hover)]">
                    <td className="py-1.5 px-2.5 font-medium text-fg">{title}</td>
                    <td className="py-1.5 px-2">
                      <input
                        type="number"
                        value={it.price ?? 0}
                        onChange={(e) =>
                          onChangeSpecialMulti({
                            ...specialMulti,
                            train_shop: {
                              ...specialMulti.train_shop,
                              by_title: { ...tsItems, [title]: { ...it, price: toNum(e.target.value, 0) } },
                            },
                          })
                        }
                        className="field w-20 text-center font-mono-code num"
                      />
                    </td>
                    <td className="py-1.5 px-2">
                      <input
                        type="number"
                        value={it.weight ?? 80}
                        onChange={(e) =>
                          onChangeSpecialMulti({
                            ...specialMulti,
                            train_shop: {
                              ...specialMulti.train_shop,
                              by_title: { ...tsItems, [title]: { ...it, weight: toNum(e.target.value, 0) } },
                            },
                          })
                        }
                        className="field w-20 text-center font-mono-code num"
                      />
                    </td>
                    <td className="py-1.5 px-2 text-right">
                      <Button
                        variant="danger"
                        size="sm"
                        icon={<Trash2 className="w-3 h-3" />}
                        onClick={() => {
                          const next = { ...tsItems };
                          delete next[title];
                          onChangeSpecialMulti({ ...specialMulti, train_shop: { ...specialMulti.train_shop, by_title: next } });
                        }}
                      />
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="space-y-1">
          <div className="text-[11px] text-fg-3">直接退出的忽略面板关键词（逗号分隔）</div>
          <CsvInput
            values={specialMulti.ignored_panels?.keywords}
            onChangeValues={(keywords) =>
              onChangeSpecialMulti({
                ...specialMulti,
                ignored_panels: { keywords },
              })
            }
            className="field w-full"
          />
        </div>
      </Panel>

      <Panel
        title="梦境交织（织梦）单角色权重"
        meta="自动选择画面中权重最高的 2 位角色"
        actions={
          <div className="flex items-center gap-1.5">
            <input
              list="studio-dl-dw-chars"
              value={newDw}
              onChange={(e) => setNewDw(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") addDreamRole();
              }}
              placeholder="新增织梦角色…"
              className="field w-36"
            />
            <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addDreamRole}>
              添加
            </Button>
          </div>
        }
      >
        <div className="max-h-[420px] overflow-y-auto border border-line rounded-md">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
              <tr className="border-b border-line text-[11px] text-fg-3">
                <th className="py-2 px-2.5 w-28 font-medium">角色名</th>
                <th className="py-2 px-2 w-24 font-medium">权重</th>
                <th className="py-2 px-2 font-medium">备注</th>
                <th className="py-2 px-2 w-12 text-right font-medium">删</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {Object.entries(dwRoles).map(([rn, it]) => (
                <tr key={rn} className="hover:bg-[var(--hover)]">
                  <td className="py-1.5 px-2.5 font-medium text-fg">{rn}</td>
                  <td className="py-1.5 px-2">
                    <input
                      type="number"
                      value={it.weight ?? 80}
                      onChange={(e) =>
                        onChangeDreamweave({
                          ...dreamweave,
                          by_role: { ...dwRoles, [rn]: { ...it, weight: toNum(e.target.value, 0) } },
                        })
                      }
                      className="field w-20 text-center font-mono-code num"
                    />
                  </td>
                  <td className="py-1.5 px-2">
                    <input
                      value={it.notes || ""}
                      onChange={(e) =>
                        onChangeDreamweave({
                          ...dreamweave,
                          by_role: { ...dwRoles, [rn]: { ...it, notes: e.target.value } },
                        })
                      }
                      className="field w-full"
                    />
                  </td>
                  <td className="py-1.5 px-2 text-right">
                    <Button
                      variant="danger"
                      size="sm"
                      icon={<Trash2 className="w-3 h-3" />}
                      onClick={() => {
                        const next = { ...dwRoles };
                        delete next[rn];
                        onChangeDreamweave({ ...dreamweave, by_role: next });
                      }}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <datalist id="studio-dl-dw-chars">
          {allCharacterNames.map((n) => (
            <option key={n} value={n} />
          ))}
        </datalist>
      </Panel>
    </div>
  );
}

// ==================== 7. 特殊伙伴 / 环境替代规则 ====================
interface OverridesProps {
  config: OverridesConfig;
  allCharacterNames: string[];
  allEnvironmentTitles: string[];
  onChange: (next: OverridesConfig) => void;
}

export function OverridesEditor({ config, allCharacterNames, allEnvironmentTitles, onChange }: OverridesProps) {
  const rules = config.rules || [];
  const [selectedIdx, setSelectedIdx] = useState(0);
  const safeIdx = Math.min(selectedIdx, Math.max(0, rules.length - 1));
  const cur = rules[safeIdx];

  const updateRule = (idx: number, updater: (r: OverrideRule) => OverrideRule) => {
    const next = rules.map((r, i) => (i === idx ? updater(r) : r));
    onChange({ ...config, rules: next });
  };

  const addRule = () => {
    let maxId = 0;
    rules.forEach((r) => {
      const m = /^rule_(\d+)$/i.exec(String(r?.rule_id || "").trim());
      if (m) maxId = Math.max(maxId, Number(m[1]));
    });
    let nextNum = maxId + 1;
    let newId = `rule_${nextNum}`;
    while (rules.some((r) => r?.rule_id === newId)) {
      nextNum += 1;
      newId = `rule_${nextNum}`;
    }
    const added: OverrideRule = {
      rule_id: newId,
      enabled: true,
      priority: 10 + rules.length * 10,
      when: { partner_names: [], environments: [], stages: [] },
      overrides: { preferred_roles: [], forbidden_roles: [] },
    };
    onChange({ ...config, rules: [...rules, added] });
    setSelectedIdx(rules.length);
  };

  const deleteCurrent = () => {
    const next = rules.filter((_, i) => i !== safeIdx);
    onChange({ ...config, rules: next });
    setSelectedIdx(Math.max(0, safeIdx - 1));
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <Panel
        className="lg:col-span-4"
        title={`规则列表 (${rules.length})`}
        actions={
          <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={addRule}>
            新增规则
          </Button>
        }
      >
        {rules.length === 0 ? (
          <EmptyState title="暂无替代规则" hint="点击右上角新增规则" />
        ) : (
          <div className="space-y-1.5 max-h-[500px] overflow-y-auto pr-1">
            {rules.map((r, idx) => {
              const active = idx === safeIdx;
              const enabled = r.enabled !== false;
              return (
                <button
                  key={`${r.rule_id}_${idx}`}
                  type="button"
                  onClick={() => setSelectedIdx(idx)}
                  className="w-full text-left card-inset p-2.5 transition-colors cursor-pointer"
                  style={active ? { borderColor: "var(--accent-line)", background: "var(--accent-soft)" } : undefined}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono-code font-medium text-[12px] text-fg truncate">{r.rule_id}</span>
                    <span
                      className="px-1.5 py-0.5 rounded text-[10px]"
                      style={{
                        background: enabled ? "var(--ok-soft)" : "var(--warn-soft)",
                        color: enabled ? "var(--ok)" : "var(--warn)",
                      }}
                    >
                      {enabled ? "启用" : "停用"}
                    </span>
                  </div>
                  <div className="text-[11px] text-fg-3 mt-0.5">优先级: {r.priority ?? 10}</div>
                </button>
              );
            })}
          </div>
        )}
      </Panel>

      <div className="lg:col-span-8">
        {!cur ? (
          <Panel title="规则详情">
            <EmptyState title="请选择或新增一条替代规则" />
          </Panel>
        ) : (
          <Panel
            title={`编辑规则：${cur.rule_id}`}
            actions={
              <div className="flex items-center gap-2">
                <span className="text-[11px] text-fg-2">启用</span>
                <Switch checked={cur.enabled !== false} onChange={(v) => updateRule(safeIdx, (r) => ({ ...r, enabled: v }))} label="启用规则" />
                <Button variant="danger" size="sm" icon={<Trash2 className="w-3 h-3" />} onClick={deleteCurrent}>
                  删除
                </Button>
              </div>
            }
          >
            <div className="space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">规则编号</div>
                  <input
                    value={cur.rule_id}
                    onChange={(e) => updateRule(safeIdx, (r) => ({ ...r, rule_id: e.target.value }))}
                    onBlur={(e) =>
                      updateRule(safeIdx, (r) => ({
                        ...r,
                        rule_id: e.target.value.trim() || `rule_${safeIdx + 1}`,
                      }))
                    }
                    className="field font-mono-code w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">优先级（越小越先生效）</div>
                  <input
                    type="number"
                    value={cur.priority ?? 10}
                    onChange={(e) => updateRule(safeIdx, (r) => ({ ...r, priority: toNum(e.target.value, 10) }))}
                    className="field font-mono-code num w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">生效阶段前缀（逗号分隔，如 1-, 2-1）</div>
                  <CsvInput
                    values={cur.when?.stages}
                    onChangeValues={(stages) => updateRule(safeIdx, (r) => ({ ...r, when: { ...(r.when || {}), stages } }))}
                    className="field w-full"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">匹配奇遇伙伴名（逗号分隔）</div>
                  <CsvInput
                    values={cur.when?.partner_names}
                    onChangeValues={(partner_names) => updateRule(safeIdx, (r) => ({ ...r, when: { ...(r.when || {}), partner_names } }))}
                    className="field w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">匹配投资环境（逗号分隔）</div>
                  <CsvInput
                    list="studio-dl-ov-envs"
                    values={cur.when?.environments}
                    onChangeValues={(environments) => updateRule(safeIdx, (r) => ({ ...r, when: { ...(r.when || {}), environments } }))}
                    className="field w-full"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">覆盖留钱底线（空=不覆盖）</div>
                  <input
                    type="number"
                    value={cur.overrides?.gold_floor_override ?? ""}
                    onChange={(e) =>
                      updateRule(safeIdx, (r) => ({ ...r, overrides: { ...(r.overrides || {}), gold_floor_override: toOptNum(e.target.value) } }))
                    }
                    className="field font-mono-code num w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">覆盖利息上限（空=不覆盖）</div>
                  <input
                    type="number"
                    value={cur.overrides?.interest_cap_override ?? ""}
                    onChange={(e) =>
                      updateRule(safeIdx, (r) => ({ ...r, overrides: { ...(r.overrides || {}), interest_cap_override: toOptNum(e.target.value) } }))
                    }
                    className="field font-mono-code num w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">覆盖目标人口等级（空=不覆盖）</div>
                  <input
                    type="number"
                    value={cur.overrides?.target_level_override ?? ""}
                    onChange={(e) =>
                      updateRule(safeIdx, (r) => ({ ...r, overrides: { ...(r.overrides || {}), target_level_override: toOptNum(e.target.value) } }))
                    }
                    className="field font-mono-code num w-full"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">优先购买 / 保留角色（逗号分隔）</div>
                  <CsvInput
                    list="studio-dl-ov-chars"
                    values={cur.overrides?.preferred_roles}
                    onChangeValues={(preferred_roles) =>
                      updateRule(safeIdx, (r) => ({ ...r, overrides: { ...(r.overrides || {}), preferred_roles } }))
                    }
                    className="field w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="text-[11px] text-fg-3">禁止购买角色（逗号分隔）</div>
                  <CsvInput
                    list="studio-dl-ov-chars"
                    values={cur.overrides?.forbidden_roles}
                    onChangeValues={(forbidden_roles) =>
                      updateRule(safeIdx, (r) => ({ ...r, overrides: { ...(r.overrides || {}), forbidden_roles } }))
                    }
                    className="field w-full"
                  />
                </label>
              </div>
            </div>
            <datalist id="studio-dl-ov-chars">
              {allCharacterNames.map((n) => (
                <option key={n} value={n} />
              ))}
            </datalist>
            <datalist id="studio-dl-ov-envs">
              {allEnvironmentTitles.map((n) => (
                <option key={n} value={n} />
              ))}
            </datalist>
          </Panel>
        )}
      </div>
    </div>
  );
}
