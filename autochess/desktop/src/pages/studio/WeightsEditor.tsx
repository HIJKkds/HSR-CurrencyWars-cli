import { useMemo, useRef, useState } from "react";
import { Download, RotateCcw, Search, Upload } from "lucide-react";
import { Button, Panel, Segmented } from "../../components/ui";
import type { BondClassifierBond, RoleClassifierCharacter, WeightsData } from "../../types/studio";

type SubTab = "characters" | "bonds" | "info";
const costVar = (cost: number): string => `var(--cost-${Math.max(1, Math.min(5, cost || 1))})`;
const bondNamesOf = (c: RoleClassifierCharacter): string[] => [
  ...(c.multi_bonds || []).map((b) => (typeof b === "object" ? b.name : b)),
  c.single_bond ? (typeof c.single_bond === "object" ? c.single_bond.name : c.single_bond) : "",
].filter(Boolean);

interface Props {
  data: WeightsData;
  onChange: (next: WeightsData) => void;
  onNotify: (msg: string) => void;
}

export function WeightsEditor({ data, onChange, onNotify }: Props) {
  const [subTab, setSubTab] = useState<SubTab>("characters");
  const [charSearch, setCharSearch] = useState("");
  const [bondSearch, setBondSearch] = useState("");
  const fileRef = useRef<HTMLInputElement | null>(null);

  const characters = data.characters || [];
  const bonds = data.bonds || [];
  const candidateMainBonds = data.candidate_main_bonds || [];

  const groupedChars = useMemo(() => {
    const q = charSearch.trim().toLowerCase();
    const groups: Record<number, RoleClassifierCharacter[]> = { 1: [], 2: [], 3: [], 4: [], 5: [] };
    let count = 0;
    characters.forEach((c) => {
      const text = `${c.name} ${bondNamesOf(c).join(" ")} ${c.position || ""}`.toLowerCase();
      if (!q || text.includes(q)) {
        const cost = Math.max(1, Math.min(5, c.cost || 1));
        groups[cost].push(c);
        count += 1;
      }
    });
    return { groups, count };
  }, [characters, charSearch]);

  const filteredBonds = useMemo(() => {
    const q = bondSearch.trim().toLowerCase();
    return bonds.filter((b) => !q || b.name.toLowerCase().includes(q));
  }, [bonds, bondSearch]);

  const updateCharScore = (name: string, score: number) => {
    onChange({
      ...data,
      characters: characters.map((c) => (c.name === name ? { ...c, base_score: score } : c)),
    });
  };

  const updateBondWeight = (name: string, weight: number) => {
    onChange({
      ...data,
      bonds: bonds.map((b) => (b.name === name ? { ...b, base_weight: weight } : b)),
    });
  };

  const resetCharacters = () => {
    onChange({ ...data, characters: characters.map((c) => ({ ...c, base_score: 100 })) });
    onNotify(`已重置 ${characters.length} 名角色基础分为 100（请点击保存落盘）`);
  };

  const resetBonds = () => {
    onChange({ ...data, bonds: bonds.map((b) => ({ ...b, base_weight: 1.0 })) });
    onNotify(`已重置 ${bonds.length} 个羁绊权重为 1.0（请点击保存落盘）`);
  };

  const exportJson = () => {
    const blob = new Blob([JSON.stringify({ characters, bonds }, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "currency_war_weights_export.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    onNotify("已导出权重配置 JSON");
  };

  const handleImport = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result || "")) as unknown;
        if (Array.isArray(parsed) && parsed.length > 0) {
          const first = parsed[0] as Record<string, unknown>;
          if (first && first.cost !== undefined) {
            onChange({ ...data, characters: parsed as RoleClassifierCharacter[] });
            onNotify("已导入角色基础分列表");
            return;
          }
          if (first && (first.base_weight !== undefined || first.breakpoints !== undefined)) {
            onChange({ ...data, bonds: parsed as BondClassifierBond[] });
            onNotify("已导入羁绊权重列表");
            return;
          }
        } else if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          const obj = parsed as { characters?: RoleClassifierCharacter[]; bonds?: BondClassifierBond[] };
          if (Array.isArray(obj.characters) || Array.isArray(obj.bonds)) {
            onChange({
              ...data,
              characters: Array.isArray(obj.characters) ? obj.characters : characters,
              bonds: Array.isArray(obj.bonds) ? obj.bonds : bonds,
            });
            onNotify("已导入综合权重配置");
            return;
          }
        }
        onNotify("导入失败：JSON 格式不匹配（需包含 characters 或 bonds 数组）");
      } catch (e) {
        onNotify(`JSON 解析失败: ${e instanceof Error ? e.message : String(e)}`);
      }
    };
    reader.readAsText(file, "utf-8");
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented<SubTab>
          value={subTab}
          onChange={setSubTab}
          ariaLabel="权重视图"
          options={[
            ["characters", `角色基础分 (${characters.length})`],
            ["bonds", `羁绊基础权重 (${bonds.length})`],
            ["info", "数学公式与主羁绊池"],
          ]}
        />
        <div className="flex flex-wrap items-center gap-1.5">
          <Button variant="ghost" size="sm" icon={<RotateCcw className="w-3 h-3" />} onClick={resetCharacters}>
            重置角色分
          </Button>
          <Button variant="ghost" size="sm" icon={<RotateCcw className="w-3 h-3" />} onClick={resetBonds}>
            重置羁绊权
          </Button>
          <Button variant="secondary" size="sm" icon={<Download className="w-3 h-3" />} onClick={exportJson}>
            导出 JSON
          </Button>
          <Button variant="secondary" size="sm" icon={<Upload className="w-3 h-3" />} onClick={() => fileRef.current?.click()}>
            导入 JSON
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

      {subTab === "characters" && (
        <Panel
          title="角色基础评分"
          meta={`显示 ${groupedChars.count} / ${characters.length} 名`}
          actions={
            <label className="field flex items-center gap-1.5 w-52">
              <Search className="w-3 h-3 text-fg-3 shrink-0" />
              <input
                value={charSearch}
                onChange={(e) => setCharSearch(e.target.value)}
                placeholder="搜索角色名 / 羁绊 / 站位…"
                className="w-full bg-transparent outline-none text-[12px]"
              />
            </label>
          }
        >
          <div className="space-y-4 max-h-[540px] overflow-y-auto pr-1">
            {[5, 4, 3, 2, 1].map((cost) => {
              const list = groupedChars.groups[cost];
              if (!list || list.length === 0) return null;
              return (
                <div key={cost}>
                  <div className="flex items-center gap-2 pb-1.5 mb-2 border-b border-line">
                    <span className="w-2 h-2 rounded-full" style={{ background: costVar(cost) }} />
                    <span className="text-[12px] font-semibold text-fg">{cost} 费英雄</span>
                    <span className="text-[11px] text-fg-3">({list.length} 名)</span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2">
                    {list.map((c) => {
                      const score = typeof c.base_score === "number" ? c.base_score : 100;
                      const multi = (c.multi_bonds || []).map((b) => (typeof b === "object" ? b.name : b)).filter(Boolean);
                      const single = c.single_bond ? (typeof c.single_bond === "object" ? c.single_bond.name : c.single_bond) : "";
                      const pct = Math.max(0, Math.min(100, ((score - 30) / 120) * 100));
                      return (
                        <div key={c.name} className="card-inset p-2.5 space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium text-fg text-[12.5px] truncate">{c.name}</span>
                            <span className="text-[11px] font-mono-code" style={{ color: costVar(cost) }}>
                              {cost}费
                            </span>
                          </div>
                          <div className="flex flex-wrap gap-1">
                            <span className="chip">{c.position || "前后排"}</span>
                            {multi.map((b) => (
                              <span key={b} className={candidateMainBonds.includes(b) ? "chip chip-accent" : "chip"}>
                                {b}
                                {candidateMainBonds.includes(b) ? " ★" : ""}
                              </span>
                            ))}
                            {single && <span className="chip">{single}</span>}
                          </div>
                          <div className="flex items-center gap-2">
                            <span className="text-[11px] text-fg-3 shrink-0">基础分</span>
                            <input
                              type="range"
                              min={30}
                              max={150}
                              step={5}
                              value={Math.max(30, Math.min(150, score))}
                              style={{ "--pct": `${pct}%` } as React.CSSProperties}
                              onChange={(e) => updateCharScore(c.name, Number(e.target.value))}
                              className="range flex-1"
                            />
                            <input
                              type="number"
                              min={0}
                              max={300}
                              value={score}
                              onChange={(e) => updateCharScore(c.name, Number(e.target.value) || 0)}
                              className="field w-14 text-right font-mono-code num px-1.5"
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </Panel>
      )}

      {subTab === "bonds" && (
        <Panel
          title="羁绊基础权重"
          meta={`显示 ${filteredBonds.length} / ${bonds.length} 个 · 候选主羁绊 ${candidateMainBonds.length} 个`}
          actions={
            <label className="field flex items-center gap-1.5 w-48">
              <Search className="w-3 h-3 text-fg-3 shrink-0" />
              <input
                value={bondSearch}
                onChange={(e) => setBondSearch(e.target.value)}
                placeholder="搜索羁绊名…"
                className="w-full bg-transparent outline-none text-[12px]"
              />
            </label>
          }
        >
          <div className="max-h-[540px] overflow-y-auto border border-line rounded-md">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead className="sticky top-0 z-10" style={{ background: "var(--inset)" }}>
                <tr className="border-b border-line text-[11px] text-fg-3">
                  <th className="py-2 px-3 w-20 font-medium">ID</th>
                  <th className="py-2 px-3 font-medium">羁绊名称</th>
                  <th className="py-2 px-3 w-28 font-medium">类型</th>
                  <th className="py-2 px-3 w-32 font-medium">候选主羁绊</th>
                  <th className="py-2 px-3 w-56 font-medium">基础权重</th>
                  <th className="py-2 px-3 w-28 text-right font-medium">主羁绊估算 (×5)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {filteredBonds.map((b) => {
                  const isCand = candidateMainBonds.includes(b.name);
                  const w = typeof b.base_weight === "number" ? b.base_weight : 1.0;
                  const pct = Math.max(0, Math.min(100, (w / 3) * 100));
                  return (
                    <tr key={b.name} className="hover:bg-[var(--hover)]">
                      <td className="py-2 px-3 font-mono-code text-fg-3">{b.id || "-"}</td>
                      <td className="py-2 px-3 font-medium text-fg">{b.name}</td>
                      <td className="py-2 px-3">
                        <span className="chip">{b.type || (b.category === "INDEPENDENT" ? "单人专属" : "多人羁绊")}</span>
                      </td>
                      <td className="py-2 px-3">
                        {isCand ? <span className="chip chip-accent">★ 候选主羁绊</span> : <span className="text-fg-4">-</span>}
                      </td>
                      <td className="py-2 px-3">
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min={0}
                            max={3}
                            step={0.1}
                            value={Math.max(0, Math.min(3, w))}
                            style={{ "--pct": `${pct}%` } as React.CSSProperties}
                            onChange={(e) => updateBondWeight(b.name, Number(e.target.value))}
                            className="range w-28"
                          />
                          <input
                            type="number"
                            min={0}
                            max={10}
                            step={0.1}
                            value={w}
                            onChange={(e) => updateBondWeight(b.name, Number(e.target.value) || 0)}
                            className="field w-16 text-right font-mono-code num px-1.5"
                          />
                        </div>
                      </td>
                      <td className="py-2 px-3 text-right font-mono-code font-semibold text-accent">{(w * 5).toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {subTab === "info" && (
        <Panel title="决策评分数学公式与主羁绊池说明">
          <div className="space-y-3 text-[12px] text-fg-2 leading-relaxed">
            <div className="card-inset p-3 space-y-1.5">
              <div className="font-semibold text-fg">1. 角色连乘评分公式</div>
              <div className="font-mono-code text-accent bg-[var(--bg)] px-3 py-2 rounded border border-line">
                RoleScore(c) = BaseScore(c) × ∏(b ∈ Bonds(c)) EffectiveWeight(b)
              </div>
              <p className="text-fg-3">当某个羁绊被推算为本局主羁绊时，其有效权重动态放大至 5.0 倍；其余羁绊按基础权重连乘。</p>
            </div>
            <div className="card-inset p-3 space-y-1.5">
              <div className="font-semibold text-fg">2. 当前赛季候选主羁绊池（共 {candidateMainBonds.length} 项）</div>
              <div className="flex flex-wrap gap-1.5">
                {candidateMainBonds.length === 0 ? (
                  <span className="text-fg-3">暂无配置</span>
                ) : (
                  candidateMainBonds.map((b) => (
                    <span key={b} className="chip chip-accent">
                      {b}
                    </span>
                  ))
                )}
              </div>
            </div>
            <div className="card-inset p-3 space-y-1.5">
              <div className="font-semibold text-fg">3. 金币花费意愿函数</div>
              <div className="font-mono-code text-fg-2 bg-[var(--bg)] px-3 py-2 rounded border border-line">
                min_spend_gold_threshold = 10; &lt;30G→0.20, &lt;50G→0.52, &lt;70G→0.85, ≥70G→1.0 (+1.0 若主羁绊 &lt;3人)
              </div>
            </div>
          </div>
        </Panel>
      )}
    </div>
  );
}
