import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import { Button, Panel, Segmented } from "../../components/ui";
import type { BondClassificationsData, RoleClassificationsData } from "../../types/studio";

const costVar = (cost: number): string => `var(--cost-${Math.max(1, Math.min(5, cost || 1))})`;

// ==================== 角色职责分类 ====================
const ROLE_TYPES = ["主c", "辅助", "生存"] as const;

interface RoleClassifierProps {
  data: RoleClassificationsData;
  onChange: (next: RoleClassificationsData) => void;
}

export function RoleClassifierEditor({ data, onChange }: RoleClassifierProps) {
  const [search, setSearch] = useState("");
  const [bondFilter, setBondFilter] = useState("");
  const [costFilter, setCostFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState("");

  const chars = useMemo(
    () => [...(data.characters || [])].sort((a, b) => (b.cost || 0) - (a.cost || 0) || a.name.localeCompare(b.name, "zh-CN")),
    [data.characters],
  );
  const roles = data.roles || {};

  const getBonds = (ch: (typeof chars)[number]) =>
    (ch.multi_bonds || []).map((b) => (typeof b === "object" ? b.name : b)).filter(Boolean);

  const allBondOptions = useMemo(() => {
    const s = new Set<string>();
    chars.forEach((c) => getBonds(c).forEach((b) => s.add(b)));
    return Array.from(s).sort((a, b) => a.localeCompare(b, "zh-CN"));
  }, [chars]);

  const stats = useMemo(() => {
    let carry = 0,
      support = 0,
      sustain = 0,
      multi = 0,
      none = 0;
    chars.forEach((c) => {
      const t = roles[c.name] || [];
      if (t.includes("主c")) carry++;
      if (t.includes("辅助")) support++;
      if (t.includes("生存")) sustain++;
      if (t.length >= 2) multi++;
      if (t.length === 0) none++;
    });
    return { total: chars.length, carry, support, sustain, multi, none };
  }, [chars, roles]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return chars.filter((ch) => {
      const bonds = getBonds(ch);
      const types = roles[ch.name] || [];
      if (costFilter && String(ch.cost) !== costFilter) return false;
      if (bondFilter && !bonds.includes(bondFilter)) return false;
      if (typeFilter === "NONE" && types.length > 0) return false;
      if (typeFilter && typeFilter !== "NONE" && !types.includes(typeFilter)) return false;
      if (q) {
        const hay = `${ch.name} ${bonds.join(" ")} ${(ch.aliases || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [chars, roles, search, bondFilter, costFilter, typeFilter]);

  const toggleRoleType = (roleName: string, t: string) => {
    const cur = Array.isArray(roles[roleName]) ? [...roles[roleName]] : [];
    const idx = cur.indexOf(t);
    if (idx >= 0) cur.splice(idx, 1);
    else cur.push(t);
    const ordered = ROLE_TYPES.filter((x) => cur.includes(x));
    onChange({ ...data, roles: { ...roles, [roleName]: ordered } });
  };

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 md:grid-cols-6 gap-2">
        {[
          { label: "全部角色", val: stats.total, color: "var(--text)" },
          { label: "主c 角色", val: stats.carry, color: "var(--warn)" },
          { label: "辅助 角色", val: stats.support, color: "var(--info)" },
          { label: "生存 角色", val: stats.sustain, color: "var(--ok)" },
          { label: "多职责兼修", val: stats.multi, color: "var(--accent)" },
          { label: "未分类", val: stats.none, color: "var(--danger)" },
        ].map((s) => (
          <div key={s.label} className="surface-card px-3 py-2">
            <div className="text-[11px] text-fg-3">{s.label}</div>
            <div className="text-[18px] font-bold font-mono-code num mt-0.5" style={{ color: s.color }}>
              {s.val}
            </div>
          </div>
        ))}
      </div>

      <Panel
        title="角色职责多选分类"
        meta={`显示 ${filtered.length} / ${chars.length} · 不互斥多选`}
        actions={
          <div className="flex items-center gap-1.5 flex-wrap">
            <label className="field flex items-center gap-1.5 w-44">
              <Search className="w-3 h-3 text-fg-3 shrink-0" />
              <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="搜索角色 / 羁绊…" className="w-full bg-transparent outline-none text-[12px]" />
            </label>
            <select value={bondFilter} onChange={(e) => setBondFilter(e.target.value)} className="field w-32">
              <option value="">全部羁绊</option>
              {allBondOptions.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </div>
        }
      >
        <div className="flex flex-wrap gap-2 mb-3">
          <div className="flex gap-1 flex-wrap">
            {["", "5", "4", "3", "2", "1"].map((c) => (
              <Button key={c || "all"} size="sm" pressed={costFilter === c} onClick={() => setCostFilter(c)}>
                {c ? `${c}费` : "全费用"}
              </Button>
            ))}
          </div>
          <div className="flex gap-1 flex-wrap">
            {["", "主c", "辅助", "生存", "NONE"].map((t) => (
              <Button key={t || "all"} size="sm" pressed={typeFilter === t} onClick={() => setTypeFilter(t)}>
                {t === "" ? "全职责" : t === "NONE" ? "未分类" : t}
              </Button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2 max-h-[500px] overflow-y-auto pr-1">
          {filtered.map((ch) => {
            const bonds = getBonds(ch);
            const types = roles[ch.name] || [];
            const cost = ch.cost || 1;
            return (
              <div
                key={ch.name}
                className="card-inset p-2.5 space-y-2"
                style={{
                  borderTop: `2px solid ${costVar(cost)}`,
                  ...(types.length === 0 ? { borderColor: "var(--danger)" } : {}),
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[13px] text-fg">{ch.name}</span>
                  <div className="flex items-center gap-1">
                    <span className="chip font-mono-code" style={{ color: costVar(cost) }}>
                      {cost}费
                    </span>
                    <span className="chip">{ch.position || "前后排"}</span>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1 min-h-[20px]">
                  {bonds.length > 0 ? bonds.map((b) => <span key={b} className="chip">{b}</span>) : <span className="text-[11px] text-fg-4">无通用羁绊</span>}
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  {ROLE_TYPES.map((t) => {
                    const sel = types.includes(t);
                    const tone = t === "主c" ? "var(--warn)" : t === "辅助" ? "var(--info)" : "var(--ok)";
                    const toneSoft = t === "主c" ? "var(--warn-soft)" : t === "辅助" ? "var(--info-soft)" : "var(--ok-soft)";
                    return (
                      <button
                        key={t}
                        type="button"
                        onClick={() => toggleRoleType(ch.name, t)}
                        className="py-1.5 rounded-md text-[12px] font-medium cursor-pointer transition-colors"
                        style={{
                          background: sel ? toneSoft : "var(--card)",
                          color: sel ? tone : "var(--text-3)",
                          border: `1px solid ${sel ? tone : "var(--border)"}`,
                        }}
                      >
                        {t}
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
}

// ==================== 羁绊定位分类 ====================
const BOND_TYPES = ["主攻", "辅助", "陷阱"] as const;
type BondScope = "multi" | "all" | "single";

interface BondClassifierProps {
  data: BondClassificationsData;
  onChange: (next: BondClassificationsData) => void;
}

export function BondClassifierEditor({ data, onChange }: BondClassifierProps) {
  const [search, setSearch] = useState("");
  const [scope, setScope] = useState<BondScope>("multi");
  const [typeFilter, setTypeFilter] = useState("");

  const allBonds = useMemo(
    () =>
      [...(data.bonds || [])].sort((a, b) => {
        const sa = String(a.type || "").includes("单人") ? 1 : 0;
        const sb = String(b.type || "").includes("单人") ? 1 : 0;
        return sa - sb || (b.character_count || 0) - (a.character_count || 0) || a.name.localeCompare(b.name, "zh-CN");
      }),
    [data.bonds],
  );
  const bondMap = data.classifications || {};

  const memberSets = useMemo(() => {
    const map: Record<string, Set<string>> = {};
    allBonds.forEach((b) => {
      map[b.name] = new Set((b.characters || []).map((m) => (typeof m === "object" ? m.name : m)).filter(Boolean));
    });
    return map;
  }, [allBonds]);

  const getOverlappingSupports = (offBondName: string) => {
    const mSet = memberSets[offBondName] || new Set();
    const matches: Array<{ name: string; shared: string[] }> = [];
    allBonds.forEach((b) => {
      if (b.name === offBondName) return;
      const types = bondMap[b.name] || [];
      if (!types.includes("辅助") || types.includes("陷阱")) return;
      const shared: string[] = [];
      (memberSets[b.name] || new Set()).forEach((m) => {
        if (mSet.has(m)) shared.push(m);
      });
      if (shared.length > 0) matches.push({ name: b.name, shared });
    });
    matches.sort((a, b) => b.shared.length - a.shared.length);
    return matches;
  };

  const stats = useMemo(() => {
    let off = 0,
      sup = 0,
      dual = 0,
      trap = 0,
      none = 0;
    allBonds.forEach((b) => {
      const t = bondMap[b.name] || [];
      const isOff = t.includes("主攻") && !t.includes("陷阱");
      const isSup = t.includes("辅助") && !t.includes("陷阱");
      if (isOff) off++;
      if (isSup) sup++;
      if (isOff && isSup) dual++;
      if (t.includes("陷阱")) trap++;
      if (t.length === 0) none++;
    });
    return { total: allBonds.length, off, sup, dual, trap, none };
  }, [allBonds, bondMap]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allBonds.filter((b) => {
      const isSingle = String(b.type || "").includes("单人");
      if (scope === "multi" && isSingle) return false;
      if (scope === "single" && !isSingle) return false;
      const types = bondMap[b.name] || [];
      if (typeFilter === "NONE" && types.length > 0) return false;
      if (typeFilter && typeFilter !== "NONE" && !types.includes(typeFilter)) return false;
      if (q) {
        const members = (b.characters || []).map((m) => (typeof m === "object" ? m.name : m)).join(" ");
        if (!`${b.name} ${members}`.toLowerCase().includes(q)) return false;
      }
      return true;
    });
  }, [allBonds, bondMap, scope, typeFilter, search]);

  const toggleBondType = (bname: string, t: string) => {
    const cur = Array.isArray(bondMap[bname]) ? [...bondMap[bname]] : [];
    const idx = cur.indexOf(t);
    if (idx >= 0) cur.splice(idx, 1);
    else cur.push(t);
    const ordered = BOND_TYPES.filter((x) => cur.includes(x));
    onChange({ ...data, classifications: { ...bondMap, [bname]: ordered } });
  };

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 md:grid-cols-6 gap-2">
        {[
          { label: "全部羁绊", val: stats.total, color: "var(--text)" },
          { label: "主攻 羁绊", val: stats.off, color: "var(--warn)" },
          { label: "辅助 羁绊", val: stats.sup, color: "var(--ok)" },
          { label: "主攻+辅助", val: stats.dual, color: "var(--info)" },
          { label: "陷阱（屏蔽）", val: stats.trap, color: "var(--danger)" },
          { label: "未分类", val: stats.none, color: "var(--text-3)" },
        ].map((s) => (
          <div key={s.label} className="surface-card px-3 py-2">
            <div className="text-[11px] text-fg-3">{s.label}</div>
            <div className="text-[18px] font-bold font-mono-code num mt-0.5" style={{ color: s.color }}>
              {s.val}
            </div>
          </div>
        ))}
      </div>

      <Panel
        title="羁绊定位分类"
        meta={`显示 ${filtered.length} / ${allBonds.length}`}
        actions={
          <div className="flex items-center gap-2 flex-wrap">
            <label className="field flex items-center gap-1.5 w-48">
              <Search className="w-3 h-3 text-fg-3 shrink-0" />
              <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="搜索羁绊名 / 成员…" className="w-full bg-transparent outline-none text-[12px]" />
            </label>
            <Segmented<BondScope>
              value={scope}
              onChange={setScope}
              ariaLabel="羁绊范围"
              options={[
                ["multi", "多人羁绊"],
                ["all", "全部"],
                ["single", "单人专属"],
              ]}
            />
          </div>
        }
      >
        <div className="flex flex-wrap gap-1 mb-3">
          {["", "主攻", "辅助", "陷阱", "NONE"].map((t) => (
            <Button key={t || "all"} size="sm" pressed={typeFilter === t} onClick={() => setTypeFilter(t)}>
              {t === "" ? "全定位" : t === "NONE" ? "未分类" : t}
            </Button>
          ))}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5 max-h-[500px] overflow-y-auto pr-1">
          {filtered.map((b) => {
            const types = bondMap[b.name] || [];
            const isTrap = types.includes("陷阱");
            const isOff = types.includes("主攻") && !isTrap;
            const isSup = types.includes("辅助") && !isTrap;
            const members = [...(b.characters || [])].sort(
              (x, y) => ((typeof y === "object" ? y.cost : 1) || 1) - ((typeof x === "object" ? x.cost : 1) || 1),
            );
            const bps = Array.isArray(b.breakpoints) && b.breakpoints.length ? b.breakpoints.join("/") : "-";
            const overlaps = isOff ? getOverlappingSupports(b.name) : [];
            const borderColor = isTrap ? "var(--danger)" : isOff ? "var(--warn)" : isSup ? "var(--ok)" : "var(--border)";

            return (
              <div key={b.name} className="card-inset p-3 space-y-2" style={{ borderLeft: `3px solid ${borderColor}` }}>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[13.5px] text-fg">{b.name}</span>
                  <div className="flex items-center gap-1">
                    <span className="chip">{b.type || "羁绊"}</span>
                    <span className="chip font-mono-code">
                      {members.length}人 · {bps}
                    </span>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1">
                  {members.map((m, idx) => {
                    const mn = typeof m === "object" ? m.name : m;
                    const mc = typeof m === "object" ? m.cost || 1 : 1;
                    return (
                      <span key={`${mn}_${idx}`} className="chip" style={{ color: costVar(mc) }}>
                        {mn} ({mc}费)
                      </span>
                    );
                  })}
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  {BOND_TYPES.map((t) => {
                    const sel = types.includes(t);
                    const tone = t === "主攻" ? "var(--warn)" : t === "辅助" ? "var(--ok)" : "var(--danger)";
                    const toneSoft = t === "主攻" ? "var(--warn-soft)" : t === "辅助" ? "var(--ok-soft)" : "var(--danger-soft)";
                    return (
                      <button
                        key={t}
                        type="button"
                        onClick={() => toggleBondType(b.name, t)}
                        className="py-1.5 rounded-md text-[12px] font-medium cursor-pointer transition-colors"
                        style={{
                          background: sel ? toneSoft : "var(--card)",
                          color: sel ? tone : "var(--text-3)",
                          border: `1px solid ${sel ? tone : "var(--border)"}`,
                        }}
                      >
                        {t}
                      </button>
                    );
                  })}
                </div>
                {isTrap ? (
                  <div className="text-[11px] text-danger bg-[var(--danger-soft)] px-2.5 py-1.5 rounded">
                    已标记为【陷阱】羁绊：本局绝不选作主攻或搭配辅助羁绊。
                  </div>
                ) : isOff ? (
                  <div className="text-[11px] text-fg-2 bg-[var(--card)] border border-line px-2.5 py-1.5 rounded">
                    {overlaps.length > 0 ? (
                      <div className="flex flex-wrap items-center gap-1">
                        <span className="text-fg-3">可配交叉【辅助】：</span>
                        {overlaps.map((ov) => (
                          <span key={ov.name} className="px-1.5 py-0.5 rounded text-[10.5px]" style={{ background: "var(--ok-soft)", color: "var(--ok)" }}>
                            {ov.name} ({ov.shared.join("/")})
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-warn">当前暂无角色交叉的【辅助】羁绊</span>
                    )}
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
}
