import { useMemo, useRef, useState } from "react";
import { ArrowDown, ArrowUp, Download, RotateCcw, Search, Upload, X } from "lucide-react";
import { Button, Panel, Segmented } from "../../components/ui";
import type { CharacterEquipmentEntry, EquipmentSynthesisTree, RoleClassifierCharacter } from "../../types/studio";

type SubTab = "char" | "weights" | "matrix";
const costVar = (cost: number): string => `var(--cost-${Math.max(1, Math.min(5, cost || 1))})`;

export interface EquipmentEditorState {
  characters: Array<RoleClassifierCharacter & { bonds: string[] }>;
  character_equipment: Record<string, CharacterEquipmentEntry>;
  baseline_character_equipment: Record<string, CharacterEquipmentEntry>;
  equipment_weights: Record<string, number>;
  baseline_equipment_weights: Record<string, number>;
  synthesis_tree: EquipmentSynthesisTree;
}

interface Props {
  state: EquipmentEditorState;
  onChange: (next: EquipmentEditorState) => void;
  onNotify: (msg: string) => void;
}

const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v)) as T;

export function EquipmentEditor({ state, onChange, onNotify }: Props) {
  const [subTab, setSubTab] = useState<SubTab>("char");
  const [selectedChar, setSelectedChar] = useState<string>(() => state.characters[0]?.name || "");
  const [charSearch, setCharSearch] = useState("");
  const [filterPos, setFilterPos] = useState<string>("all");
  const [filterCost, setFilterCost] = useState<string>("all");
  const [candSearch, setCandSearch] = useState("");
  const fileRef = useRef<HTMLInputElement | null>(null);

  const activeCharName = state.characters.some((c) => c.name === selectedChar) ? selectedChar : state.characters[0]?.name || "";
  const activeChar = state.characters.find((c) => c.name === activeCharName);
  const baseItems = useMemo(() => Object.keys(state.synthesis_tree.base_items || {}), [state.synthesis_tree]);
  const advItems = useMemo(() => Object.keys(state.synthesis_tree.advanced_items || {}), [state.synthesis_tree]);

  const filteredChars = useMemo(() => {
    const q = charSearch.trim().toLowerCase();
    return state.characters.filter((c) => {
      if (filterPos !== "all" && c.position !== filterPos) return false;
      if (filterCost !== "all" && String(c.cost) !== filterCost) return false;
      if (!q) return true;
      return c.name.toLowerCase().includes(q) || c.bonds.some((b) => b.toLowerCase().includes(q)) || (c.position || "").includes(q);
    });
  }, [state.characters, charSearch, filterPos, filterCost]);

  const activeOpts = state.character_equipment[activeCharName]?.optimal_advanced_equipments || [];

  const setCharOpts = (charName: string, opts: string[]) => {
    const cur = state.character_equipment[charName] || { name: charName, optimal_advanced_equipments: [] };
    onChange({
      ...state,
      character_equipment: {
        ...state.character_equipment,
        [charName]: { ...cur, optimal_advanced_equipments: opts },
      },
    });
  };

  const addCandidate = (advName: string) => {
    if (!activeCharName) return;
    if (activeOpts.includes(advName)) {
      onNotify(`「${advName}」已在 ${activeCharName} 的最优顺位中`);
      return;
    }
    if (activeOpts.length >= 6) {
      onNotify("最多配置 6 件最优进阶装备，请先移除某一顺位");
      return;
    }
    setCharOpts(activeCharName, [...activeOpts, advName]);
  };

  const moveRank = (idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= activeOpts.length) return;
    const next = [...activeOpts];
    [next[idx], next[target]] = [next[target], next[idx]];
    setCharOpts(activeCharName, next);
  };

  const removeRank = (idx: number) => {
    setCharOpts(
      activeCharName,
      activeOpts.filter((_, i) => i !== idx),
    );
  };

  const resetChar = () => {
    const base = state.baseline_character_equipment[activeCharName];
    if (!base) return;
    onChange({
      ...state,
      character_equipment: { ...state.character_equipment, [activeCharName]: clone(base) },
    });
    onNotify(`已恢复 ${activeCharName} 初始推荐顺位`);
  };

  const updateWeight = (name: string, val: number) => {
    onChange({ ...state, equipment_weights: { ...state.equipment_weights, [name]: val } });
  };

  const resetWeightGroup = (names: string[], label: string) => {
    const next = { ...state.equipment_weights };
    names.forEach((n) => {
      next[n] = 1.0;
    });
    onChange({ ...state, equipment_weights: next });
    onNotify(`已将 ${names.length} 件${label}权重重置为 1.0`);
  };

  const exportJson = () => {
    const dl = (obj: unknown, filename: string, delay: number) => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      window.setTimeout(() => {
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      }, delay);
    };
    dl(state.character_equipment, "character_equipment.json", 0);
    dl(state.equipment_weights, "equipment_weights.json", 200);
    onNotify("已导出 character_equipment.json 与 equipment_weights.json");
  };

  const handleImport = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const json = JSON.parse(String(reader.result || "")) as Record<string, unknown>;
        if (!json || typeof json !== "object" || Array.isArray(json)) {
          onNotify("导入失败：JSON 根结构必须为对象");
          return;
        }
        const vals = Object.values(json);
        const first = vals[0] as Record<string, unknown> | number | undefined;
        if (vals.length > 0 && first && typeof first === "object" && "optimal_advanced_equipments" in first) {
          onChange({ ...state, character_equipment: json as Record<string, CharacterEquipmentEntry> });
          onNotify("已导入角色最优装备配置");
        } else if (vals.length > 0 && typeof first === "number") {
          onChange({ ...state, equipment_weights: { ...state.equipment_weights, ...(json as Record<string, number>) } });
          onNotify("已导入装备权重配置");
        } else {
          onNotify("导入失败：无法识别的装备配置格式");
        }
      } catch (e) {
        onNotify(`解析 JSON 失败: ${e instanceof Error ? e.message : String(e)}`);
      }
    };
    reader.readAsText(file, "utf-8");
  };

  const filteredCandidates = useMemo(() => {
    const q = candSearch.trim().toLowerCase();
    return advItems.filter((name) => {
      if (!q) return true;
      const info = state.synthesis_tree.advanced_items?.[name];
      return (
        name.toLowerCase().includes(q) ||
        (info?.components || []).some((c) => c.toLowerCase().includes(q)) ||
        (info?.description || "").toLowerCase().includes(q)
      );
    });
  }, [advItems, candSearch, state.synthesis_tree]);

  const matrix = state.synthesis_tree.synthesis_tree_by_base_item || {};

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented<SubTab>
          value={subTab}
          onChange={setSubTab}
          ariaLabel="装备工作台视图"
          options={[
            ["char", "角色最优配装 (Top 6)"],
            ["weights", `装备全局权重 (${baseItems.length}+${advItems.length})`],
            ["matrix", `合成树矩阵 (${baseItems.length}×${baseItems.length})`],
          ]}
        />
        <div className="flex flex-wrap items-center gap-1.5">
          <Button variant="secondary" size="sm" icon={<Download className="w-3 h-3" />} onClick={exportJson}>
            导出 JSON
          </Button>
          <Button variant="secondary" size="sm" icon={<Upload className="w-3 h-3" />} onClick={() => fileRef.current?.click()}>
            导入 JSON
          </Button>
          <Button
            variant="danger"
            size="sm"
            icon={<RotateCcw className="w-3 h-3" />}
            onClick={() => {
              onChange({
                ...state,
                character_equipment: clone(state.baseline_character_equipment),
                equipment_weights: clone(state.baseline_equipment_weights),
              });
              onNotify("已恢复当前会话加载时的基线配置");
            }}
          >
            恢复初始
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept=".json"
            className="hidden"
            onChange={(e) => {
              handleImport(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {subTab === "char" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
          <Panel className="lg:col-span-4" title="角色列表" meta={`${filteredChars.length} / ${state.characters.length}`}>
            <div className="space-y-2 mb-2">
              <label className="field flex items-center gap-1.5 w-full">
                <Search className="w-3 h-3 text-fg-3 shrink-0" />
                <input
                  value={charSearch}
                  onChange={(e) => setCharSearch(e.target.value)}
                  placeholder="搜索角色名 / 羁绊 / 定位…"
                  className="w-full bg-transparent outline-none text-[12px]"
                />
              </label>
              <div className="flex flex-wrap gap-1">
                {["all", "前排", "后排", "前后排"].map((p) => (
                  <Button key={p} size="sm" pressed={filterPos === p} onClick={() => setFilterPos(p)}>
                    {p === "all" ? "全定位" : p}
                  </Button>
                ))}
              </div>
              <div className="flex flex-wrap gap-1">
                {["all", "5", "4", "3", "2", "1"].map((c) => (
                  <Button key={c} size="sm" pressed={filterCost === c} onClick={() => setFilterCost(c)}>
                    {c === "all" ? "全费" : `${c}费`}
                  </Button>
                ))}
              </div>
            </div>
            <div className="space-y-1.5 max-h-[460px] overflow-y-auto pr-1">
              {filteredChars.map((c) => {
                const selected = c.name === activeCharName;
                const cnt = (state.character_equipment[c.name]?.optimal_advanced_equipments || []).length;
                return (
                  <button
                    key={c.name}
                    type="button"
                    onClick={() => setSelectedChar(c.name)}
                    className="w-full text-left card-inset p-2 flex items-center justify-between gap-2 cursor-pointer transition-colors"
                    style={selected ? { borderColor: "var(--accent-line)", background: "var(--accent-soft)" } : undefined}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: costVar(c.cost) }} />
                        <span className="font-medium text-[12px] text-fg truncate">{c.name}</span>
                      </div>
                      <div className="text-[10.5px] text-fg-3 truncate mt-0.5">
                        {c.cost}费 · {c.position || "前后排"} · {c.bonds.slice(0, 2).join("/")}
                      </div>
                    </div>
                    <span className="chip font-mono-code shrink-0">{cnt}/6</span>
                  </button>
                );
              })}
            </div>
          </Panel>

          <div className="lg:col-span-8 space-y-3">
            <Panel
              title={activeChar ? `${activeChar.name}（${activeChar.cost}费 · ${activeChar.position || "前后排"}）` : "选择角色"}
              meta={activeChar ? `羁绊：${activeChar.bonds.join(" / ") || "无"}` : undefined}
              actions={
                <Button variant="secondary" size="sm" icon={<RotateCcw className="w-3 h-3" />} onClick={resetChar}>
                  重置当前角色
                </Button>
              }
            >
              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2">
                {Array.from({ length: 6 }, (_, i) => {
                  const itemName = activeOpts[i];
                  const info = itemName ? state.synthesis_tree.advanced_items?.[itemName] : undefined;
                  const comps = info?.components || [];
                  const w = itemName ? state.equipment_weights[itemName] ?? 1.0 : 1.0;
                  return (
                    <div key={i} className="card-inset p-2.5 flex flex-col justify-between gap-2 min-h-[118px]">
                      {itemName ? (
                        <>
                          <div>
                            <div className="flex items-center justify-between gap-1 mb-1">
                              <span className="chip chip-accent">第 {i + 1} 顺位</span>
                              <span className="text-[11px] font-mono-code text-fg-3">权 {w.toFixed(1)}</span>
                            </div>
                            <div className="font-semibold text-[12.5px] text-fg">{itemName}</div>
                            {comps.length >= 2 && (
                              <div className="text-[10.5px] text-fg-3 mt-0.5">
                                {comps[0]} + {comps[1]}
                              </div>
                            )}
                            {info?.description && (
                              <p className="text-[10.5px] text-fg-3 line-clamp-2 mt-1" title={info.description}>
                                {info.description}
                              </p>
                            )}
                          </div>
                          <div className="flex items-center justify-between pt-1.5 border-t border-line">
                            <div className="flex gap-1">
                              <Button size="sm" disabled={i === 0} onClick={() => moveRank(i, -1)} icon={<ArrowUp className="w-3 h-3" />} aria-label="上移" />
                              <Button
                                size="sm"
                                disabled={i >= activeOpts.length - 1}
                                onClick={() => moveRank(i, 1)}
                                icon={<ArrowDown className="w-3 h-3" />}
                                aria-label="下移"
                              />
                            </div>
                            <Button variant="danger" size="sm" icon={<X className="w-3 h-3" />} onClick={() => removeRank(i)}>
                              移除
                            </Button>
                          </div>
                        </>
                      ) : (
                        <div className="flex flex-col justify-center items-center h-full text-center text-fg-4 text-[11px]">
                          <span className="chip mb-1">第 {i + 1} 顺位（空）</span>
                          <span>点击下方进阶装备填入</span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </Panel>

            <Panel
              title={`进阶装备候选库 (${filteredCandidates.length})`}
              meta="点击直接添加到当前角色末尾顺位"
              actions={
                <label className="field flex items-center gap-1.5 w-48">
                  <Search className="w-3 h-3 text-fg-3 shrink-0" />
                  <input
                    value={candSearch}
                    onChange={(e) => setCandSearch(e.target.value)}
                    placeholder="筛选装备 / 散件 / 效果…"
                    className="w-full bg-transparent outline-none text-[12px]"
                  />
                </label>
              }
            >
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2 max-h-[280px] overflow-y-auto pr-1">
                {filteredCandidates.map((advName) => {
                  const info = state.synthesis_tree.advanced_items?.[advName];
                  const comps = info?.components || [];
                  const inUse = activeOpts.includes(advName);
                  return (
                    <button
                      key={advName}
                      type="button"
                      onClick={() => addCandidate(advName)}
                      className="card-inset p-2 text-left transition-colors cursor-pointer hover:border-[var(--accent-line)]"
                      style={inUse ? { opacity: 0.55, borderStyle: "dashed" } : undefined}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-medium text-[12px] text-fg truncate">{advName}</span>
                        <span className="text-[10.5px] shrink-0" style={{ color: inUse ? "var(--warn)" : "var(--accent)" }}>
                          {inUse ? "已选" : "+ 添加"}
                        </span>
                      </div>
                      {comps.length >= 2 && (
                        <div className="text-[10.5px] text-fg-3 mt-0.5">
                          {comps[0]} + {comps[1]}
                        </div>
                      )}
                      {info?.description && (
                        <div className="text-[10.5px] text-fg-3 line-clamp-2 mt-0.5" title={info.description}>
                          {info.description}
                        </div>
                      )}
                    </button>
                  );
                })}
              </div>
            </Panel>
          </div>
        </div>
      )}

      {subTab === "weights" && (
        <div className="space-y-3">
          <Panel
            title={`基础装备决策权重 (${baseItems.length})`}
            actions={
              <Button variant="secondary" size="sm" onClick={() => resetWeightGroup(baseItems, "基础装备")}>
                全部重置为 1.0
              </Button>
            }
          >
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2">
              {baseItems.map((name) => {
                const info = state.synthesis_tree.base_items?.[name];
                const w = state.equipment_weights[name] ?? 1.0;
                const pct = Math.max(0, Math.min(100, (w / 10) * 100));
                return (
                  <div key={name} className="card-inset p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-fg text-[12px]">{name}</span>
                      <span className="chip">基础</span>
                    </div>
                    {info?.description && <div className="text-[11px] text-fg-3">{info.description}</div>}
                    <div className="flex items-center gap-2">
                      <input
                        type="range"
                        min={0.1}
                        max={10}
                        step={0.1}
                        value={Math.max(0.1, Math.min(10, w))}
                        style={{ "--pct": `${pct}%` } as React.CSSProperties}
                        onChange={(e) => updateWeight(name, Number(e.target.value))}
                        className="range flex-1"
                      />
                      <input
                        type="number"
                        min={0}
                        max={10}
                        step={0.1}
                        value={w}
                        onChange={(e) => updateWeight(name, Number(e.target.value) || 0)}
                        className="field w-14 text-center font-mono-code num px-1"
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </Panel>

          <Panel
            title={`进阶装备决策权重 (${advItems.length})`}
            actions={
              <Button variant="secondary" size="sm" onClick={() => resetWeightGroup(advItems, "进阶装备")}>
                全部重置为 1.0
              </Button>
            }
          >
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2 max-h-[420px] overflow-y-auto pr-1">
              {advItems.map((name) => {
                const info = state.synthesis_tree.advanced_items?.[name];
                const comps = info?.components || [];
                const w = state.equipment_weights[name] ?? 1.0;
                const pct = Math.max(0, Math.min(100, (w / 10) * 100));
                return (
                  <div key={name} className="card-inset p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-fg text-[12px] truncate">{name}</span>
                      {comps.length >= 2 && (
                        <span className="text-[10.5px] text-fg-3 shrink-0">
                          {comps[0]}+{comps[1]}
                        </span>
                      )}
                    </div>
                    {info?.description && (
                      <div className="text-[10.5px] text-fg-3 line-clamp-2" title={info.description}>
                        {info.description}
                      </div>
                    )}
                    <div className="flex items-center gap-2">
                      <input
                        type="range"
                        min={0.1}
                        max={10}
                        step={0.1}
                        value={Math.max(0.1, Math.min(10, w))}
                        style={{ "--pct": `${pct}%` } as React.CSSProperties}
                        onChange={(e) => updateWeight(name, Number(e.target.value))}
                        className="range flex-1"
                      />
                      <input
                        type="number"
                        min={0}
                        max={10}
                        step={0.1}
                        value={w}
                        onChange={(e) => updateWeight(name, Number(e.target.value) || 0)}
                        className="field w-14 text-center font-mono-code num px-1"
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </Panel>
        </div>
      )}

      {subTab === "matrix" && (
        <Panel title={`${baseItems.length}×${baseItems.length} 装备合成配方对照矩阵`} meta="横竖坐标两件散件交叉合成对应进阶装备">
          <div className="overflow-x-auto border border-line rounded-md">
            <table className="w-full text-center border-collapse text-[11.5px]">
              <thead>
                <tr style={{ background: "var(--inset)" }}>
                  <th className="p-2 border border-line text-fg-3 font-medium">散件交叉</th>
                  {baseItems.map((b) => (
                    <th key={b} className="p-2 border border-line text-accent font-medium">
                      {b}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {baseItems.map((row) => (
                  <tr key={row}>
                    <th className="p-2 border border-line text-accent font-medium" style={{ background: "var(--inset)" }}>
                      {row}
                    </th>
                    {baseItems.map((col) => {
                      const res = matrix[row]?.[col] || matrix[col]?.[row] || "-";
                      return (
                        <td key={col} className="p-2 border border-line text-fg hover:bg-[var(--accent-soft)]">
                          {res}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  );
}
