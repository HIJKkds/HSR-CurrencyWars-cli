import { useEffect, useState } from "react";
import { Plus, Sparkles, Trash2 } from "lucide-react";
import { Button, EmptyState, Panel, Switch } from "../../components/ui";
import type { AccountProfileConfig, AccountRoleStatus } from "../../types/studio";

export const ACCOUNT_KEY_ROLES: ReadonlyArray<readonly [string, string]> = [
  ["景元", "有奇缘星魂后成为强力低费一路到底主C"],
  ["丹恒·饮月", "仅绝对主C时吃奇缘星魂/高星魂质变"],
  ["流萤", "高星魂解锁击破羁绊，全试用下击破极弱"],
  ["瓦尔特", "有本体练度显著变强，可低费一路到底"],
  ["砂金·戏浪", "试用已有强度，高星魂强度爆炸"],
  ["姬子·启行", "试用仅作辅助挂件，高星魂可作主C"],
  ["千冶·刃", "高星魂可放前排当主C"],
  ["遐蝶", "高星魂主C强度显著提升"],
  ["银狼LV.999", "全试用远不如绯英，高星魂后质变"],
  ["飞霄", "具全局成长，高星魂显著质变"],
  ["昔涟", "顶级通用拐，高星魂更强"],
];

interface Props {
  config: AccountProfileConfig;
  allCharacterNames: string[];
  onChange: (next: AccountProfileConfig) => void;
}

function InvestmentScoreInput({ value, onCommit }: { value: number; onCommit: (next: number) => void }) {
  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState(String(value));
  useEffect(() => {
    if (!focused) setDraft(String(value));
  }, [value, focused]);
  return (
    <input
      type="number"
      min={0.5}
      max={2.0}
      step={0.1}
      value={focused ? draft : value}
      onFocus={() => {
        setFocused(true);
        setDraft(String(value));
      }}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        const parsed = Number.parseFloat(raw);
        if (Number.isFinite(parsed) && parsed >= 0.5 && parsed <= 2.0) {
          onCommit(parsed);
        }
      }}
      onBlur={(e) => {
        setFocused(false);
        const parsed = Number.parseFloat(e.target.value);
        const clamped = Number.isFinite(parsed) ? Math.max(0.5, Math.min(2.0, parsed)) : 1.0;
        setDraft(String(clamped));
        onCommit(clamped);
      }}
      className="field w-20 text-center font-mono-code num"
    />
  );
}

export function AccountProfileEditor({ config, allCharacterNames, onChange }: Props) {
  const [newRole, setNewRole] = useState("");
  const chars = config.characters || {};
  const entries = Object.entries(chars);

  const patchRoot = (patch: Partial<AccountProfileConfig>) => {
    onChange({ ...config, ...patch });
  };

  const addRole = (rawName: string) => {
    const clean = rawName.trim();
    if (!clean || chars[clean]) return;
    const defaultEntry: AccountRoleStatus = {
      owned: true,
      eidolon: 2,
      qiyuan_eidolon: clean === "景元" || clean === "丹恒·饮月",
      signature_lightcone: false,
      investment_score: 1.2,
    };
    patchRoot({ characters: { ...chars, [clean]: defaultEntry } });
    setNewRole("");
  };

  const patchRole = (name: string, patch: Partial<AccountRoleStatus>) => {
    const cur = chars[name];
    if (!cur) return;
    patchRoot({ characters: { ...chars, [name]: { ...cur, ...patch } } });
  };

  const removeRole = (name: string) => {
    const next = { ...chars };
    delete next[name];
    patchRoot({ characters: next });
  };

  return (
    <div className="space-y-3">
      <Panel
        title="全局开关与高星魂阈值"
        meta="实时生效于 58 维模型推理与 Agent 决策"
        actions={
          <div className="flex items-center gap-2">
            <span className="text-[11px] text-fg-2">启用自定义账号配置</span>
            <Switch checked={config.enabled !== false} onChange={(v) => patchRoot({ enabled: v })} label="启用自定义账号配置" />
          </div>
        }
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="card-inset p-2.5 flex items-center justify-between gap-3">
            <div>
              <div className="text-[12px] text-fg font-medium">高星魂判定阈值</div>
              <div className="text-[11px] text-fg-3">默认 2 魂起触发质变乘区与流萤击破解锁</div>
            </div>
            <input
              type="number"
              min={1}
              max={6}
              value={config.high_eidolon_threshold ?? 2}
              onChange={(e) =>
                patchRoot({
                  high_eidolon_threshold: Math.max(1, Math.min(6, parseInt(e.target.value || "2", 10) || 2)),
                })
              }
              className="field w-16 text-center font-mono-code num"
            />
          </div>
          <div className="card-inset p-2.5 flex items-center gap-2">
            <input
              type="text"
              list="studio-dl-characters"
              value={newRole}
              onChange={(e) => setNewRole(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") addRole(newRole);
              }}
              placeholder="输入任意标准角色名添加…"
              className="field flex-1 min-w-0"
            />
            <Button variant="primary" size="sm" icon={<Plus className="w-3 h-3" />} onClick={() => addRole(newRole)}>
              添加角色
            </Button>
          </div>
        </div>

        <div className="mt-3 pt-2.5 border-t border-line">
          <div className="flex items-center gap-1.5 text-[11px] text-fg-3 mb-2">
            <Sparkles className="w-3 h-3 text-accent" />
            <span>S2 重点质变角色快捷添加（悬停查看质变说明）：</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {ACCOUNT_KEY_ROLES.map(([name, tip]) => {
              const exists = Boolean(chars[name]);
              return (
                <Button
                  key={name}
                  variant={exists ? "secondary" : "ghost"}
                  size="sm"
                  disabled={exists}
                  title={tip}
                  onClick={() => addRole(name)}
                  className={exists ? "opacity-55" : "border border-line"}
                >
                  {exists ? `✓ ${name}` : `+ ${name}`}
                </Button>
              );
            })}
          </div>
        </div>
        <datalist id="studio-dl-characters">
          {allCharacterNames.map((n) => (
            <option key={n} value={n} />
          ))}
        </datalist>
      </Panel>

      <Panel title="已配置角色清单" meta={`共 ${entries.length} 名 · 未录入角色默认按试用计算`}>
        {entries.length === 0 ? (
          <EmptyState
            title="当前为默认「全试用」配置"
            hint="点击上方 S2 重点质变角色快捷按钮或搜索任意角色即可自定义星魂与奇缘星魂"
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead>
                <tr className="border-b border-line text-[11px] text-fg-3">
                  <th className="py-2 pr-3 font-medium">角色名</th>
                  <th className="py-2 px-2 font-medium w-20 text-center">自有本体</th>
                  <th className="py-2 px-2 font-medium w-24 text-center">星魂 (0-6)</th>
                  <th className="py-2 px-2 font-medium w-24 text-center">奇缘星魂</th>
                  <th className="py-2 px-2 font-medium w-20 text-center">专武</th>
                  <th className="py-2 px-2 font-medium w-28 text-center">练度评分</th>
                  <th className="py-2 pl-2 font-medium w-20 text-right">操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {entries.map(([name, st]) => {
                  const keyTip = ACCOUNT_KEY_ROLES.find(([n]) => n === name)?.[1];
                  return (
                    <tr key={name} className="hover:bg-[var(--hover)]">
                      <td className="py-2 pr-3">
                        <div className="font-medium text-fg">{name}</div>
                        {keyTip && <div className="text-[11px] text-fg-3 truncate max-w-[260px]" title={keyTip}>{keyTip}</div>}
                      </td>
                      <td className="py-2 px-2 text-center">
                        <div className="inline-flex justify-center">
                          <Switch checked={Boolean(st.owned)} onChange={(v) => patchRole(name, { owned: v })} label={`${name} 自有本体`} />
                        </div>
                      </td>
                      <td className="py-2 px-2 text-center">
                        <input
                          type="number"
                          min={0}
                          max={6}
                          value={st.eidolon ?? 0}
                          onChange={(e) =>
                            patchRole(name, {
                              eidolon: Math.max(0, Math.min(6, parseInt(e.target.value || "0", 10) || 0)),
                            })
                          }
                          className="field w-16 text-center font-mono-code num"
                        />
                      </td>
                      <td className="py-2 px-2 text-center">
                        <div className="inline-flex justify-center">
                          <Switch
                            checked={Boolean(st.qiyuan_eidolon)}
                            onChange={(v) => patchRole(name, { qiyuan_eidolon: v })}
                            label={`${name} 奇缘星魂`}
                          />
                        </div>
                      </td>
                      <td className="py-2 px-2 text-center">
                        <div className="inline-flex justify-center">
                          <Switch
                            checked={Boolean(st.signature_lightcone)}
                            onChange={(v) => patchRole(name, { signature_lightcone: v })}
                            label={`${name} 专武`}
                          />
                        </div>
                      </td>
                      <td className="py-2 px-2 text-center">
                        <InvestmentScoreInput
                          value={st.investment_score ?? 1.0}
                          onCommit={(score) => patchRole(name, { investment_score: score })}
                        />
                      </td>
                      <td className="py-2 pl-2 text-right">
                        <Button variant="danger" size="sm" icon={<Trash2 className="w-3 h-3" />} onClick={() => removeRole(name)}>
                          移除
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
