import { useEffect, useMemo, useRef, useState } from "react";
import { Plus, Search, Trash2 } from "lucide-react";
import { apiClient } from "../services/apiClient";
import { useAppStore } from "../store/appStore";
import { formatError, formatSeasonName } from "../utils/format";

export function StrategyPage() {
  const { seasonCatalog, toggleWishlistHero, updateWeight, showToast } = useAppStore();
  const [rightTab, setRightTab] = useState<"environment" | "strategy" | "aliases">("environment");
  const [keyword, setKeyword] = useState("");
  const [aliases, setAliases] = useState<Record<string, string>>({});
  const [newAlias, setNewAlias] = useState("");
  const [newTarget, setNewTarget] = useState("");
  const aliasesLoadedRef = useRef(false);

  useEffect(() => {
    if (rightTab === "aliases" && !aliasesLoadedRef.current) {
      aliasesLoadedRef.current = true;
      void apiClient
        .getAliases()
        .then((res) => setAliases(res.aliases || {}))
        .catch(() => {
          aliasesLoadedRef.current = false;
        });
    }
  }, [rightTab]);

  const highCost = seasonCatalog?.high_cost_characters || [];
  const wishlist = seasonCatalog?.wishlist || [];

  const weightItems = useMemo(() => {
    if (rightTab === "aliases") return [];
    const src =
      rightTab === "environment"
        ? seasonCatalog?.environments || []
        : seasonCatalog?.strategies || [];
    const q = keyword.trim().toLowerCase();
    const filtered = q
      ? src.filter(
          (i) =>
            i.title.toLowerCase().includes(q) ||
            i.description.toLowerCase().includes(q) ||
            i.rarity.toLowerCase().includes(q),
        )
      : src;
    return filtered.slice(0, 40);
  }, [seasonCatalog, rightTab, keyword]);

  const filteredAliases = useMemo(() => {
    const q = keyword.trim().toLowerCase();
    return Object.entries(aliases)
      .filter(([k, v]) => !q || k.toLowerCase().includes(q) || v.toLowerCase().includes(q))
      .slice(0, 60);
  }, [aliases, keyword]);

  const handleAddAlias = async () => {
    if (!newAlias.trim() || !newTarget.trim()) return;
    try {
      const res = await apiClient.upsertAlias(newAlias.trim(), newTarget.trim());
      setAliases(res.aliases);
      setNewAlias("");
      setNewTarget("");
      showToast("已保存简称映射");
    } catch (e) {
      showToast(formatError(e, "保存简称失败"));
    }
  };

  const handleDeleteAlias = async (k: string) => {
    try {
      const res = await apiClient.deleteAlias(k);
      setAliases(res.aliases);
    } catch (e) {
      showToast(formatError(e, "删除失败"));
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
      {/* High-Cost Wishlist */}
      <div className="lg:col-span-5 surface-card rounded-xl p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold">高费留牌</h3>
            <p className="text-xs mt-0.5" style={{ color: "var(--text-3)" }}>
              商店刷出以下角色时优先买入保留（{formatSeasonName(seasonCatalog?.season_name)}）
            </p>
          </div>
          <span
            className="text-xs px-2 py-0.5 rounded-md shrink-0"
            style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
          >
            已选 {wishlist.length} 位
          </span>
        </div>

        {highCost.length === 0 ? (
          <div className="py-8 text-center text-xs" style={{ color: "var(--text-3)" }}>
            正在加载当前赛季角色数据...
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2 max-h-[430px] overflow-y-auto pr-1">
            {highCost.map((c) => {
              const locked = wishlist.includes(c.name);
              const costLabel = c.costs.length > 1 ? `${c.costs.join("/")}费` : `${c.cost}费`;
              return (
                <button
                  key={c.id}
                  onClick={() => void toggleWishlistHero(c.name)}
                  className="p-2.5 rounded-lg flex items-center justify-between gap-2 text-xs text-left transition cursor-pointer"
                  style={{
                    background: locked ? "var(--accent-soft)" : "var(--inset)",
                    border: `1px solid ${locked ? "var(--accent)" : "var(--border)"}`,
                  }}
                >
                  <div className="min-w-0">
                    <div className="font-medium truncate">{c.name}</div>
                    <div className="text-[11px] truncate mt-0.5" style={{ color: "var(--text-3)" }}>
                      {costLabel} · {c.multi_bonds.slice(0, 2).join("/")}
                    </div>
                  </div>
                  <span
                    className="shrink-0 text-[11px]"
                    style={{ color: locked ? "var(--accent)" : "var(--text-3)" }}
                  >
                    {locked ? "保留" : "不锁"}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Weights & Alias Editor */}
      <div className="lg:col-span-7 surface-card rounded-xl p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold">
              {rightTab === "aliases" ? "简称映射维护" : "投资环境与策略权重"}
            </h3>
            <p className="text-xs mt-0.5" style={{ color: "var(--text-3)" }}>
              {rightTab === "aliases"
                ? "直接维护 data/character_alias.json 中的拼音/简称对应关系"
                : "拖动滑块即实时写回 Season 2 权重配置"}
            </p>
          </div>
          <div
            className="inline-flex p-0.5 rounded-lg text-xs"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <button
              onClick={() => setRightTab("environment")}
              className="px-2.5 py-1 rounded-md cursor-pointer"
              style={{
                background: rightTab === "environment" ? "var(--card)" : "transparent",
                color: rightTab === "environment" ? "var(--text)" : "var(--text-3)",
              }}
            >
              环境 ({seasonCatalog?.environments.length || 0})
            </button>
            <button
              onClick={() => setRightTab("strategy")}
              className="px-2.5 py-1 rounded-md cursor-pointer"
              style={{
                background: rightTab === "strategy" ? "var(--card)" : "transparent",
                color: rightTab === "strategy" ? "var(--text)" : "var(--text-3)",
              }}
            >
              策略 ({seasonCatalog?.strategies.length || 0})
            </button>
            <button
              onClick={() => setRightTab("aliases")}
              className="px-2.5 py-1 rounded-md cursor-pointer"
              style={{
                background: rightTab === "aliases" ? "var(--card)" : "transparent",
                color: rightTab === "aliases" ? "var(--text)" : "var(--text-3)",
              }}
            >
              简称映射
            </button>
          </div>
        </div>

        <div
          className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-xs"
          style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
        >
          <Search className="w-3.5 h-3.5" style={{ color: "var(--text-3)" }} />
          <input
            value={keyword}
            onChange={(e) => setKeyword(e.target.value)}
            placeholder={
              rightTab === "aliases" ? "搜索简称或角色/装备名..." : "按名称、品质或效果关键词筛选..."
            }
            className="flex-1 bg-transparent outline-none"
            style={{ color: "var(--text)" }}
          />
        </div>

        {rightTab === "aliases" ? (
          <div className="space-y-2.5 text-xs">
            <div className="flex gap-2">
              <input
                value={newAlias}
                onChange={(e) => setNewAlias(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleAddAlias();
                }}
                placeholder="简称（如 bst）"
                className="w-1/3 px-2.5 py-1.5 rounded-lg outline-none font-mono-code"
                style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text)" }}
              />
              <input
                value={newTarget}
                onChange={(e) => setNewTarget(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleAddAlias();
                }}
                placeholder="完整名称（如 不死途）"
                className="flex-1 px-2.5 py-1.5 rounded-lg outline-none"
                style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text)" }}
              />
              <button
                onClick={() => void handleAddAlias()}
                className="px-3 py-1.5 rounded-lg font-medium inline-flex items-center gap-1 cursor-pointer"
                style={{ background: "var(--accent)", color: "var(--accent-fg)" }}
              >
                <Plus className="w-3.5 h-3.5" />
                <span>添加</span>
              </button>
            </div>
            <div className="max-h-[340px] overflow-y-auto pr-1 grid grid-cols-2 gap-1.5">
              {filteredAliases.map(([k, v]) => (
                <div
                  key={k}
                  className="px-2.5 py-1.5 rounded-lg flex items-center justify-between gap-2"
                  style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
                >
                  <div className="min-w-0 truncate">
                    <span className="font-mono-code" style={{ color: "var(--accent)" }}>
                      {k}
                    </span>
                    <span className="mx-1.5" style={{ color: "var(--text-3)" }}>
                      →
                    </span>
                    <span>{v}</span>
                  </div>
                  <button
                    onClick={() => void handleDeleteAlias(k)}
                    className="p-1 rounded hover:bg-red-500/15 hover:text-red-400 cursor-pointer shrink-0"
                    style={{ color: "var(--text-3)" }}
                    title="删除"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-2.5 max-h-[380px] overflow-y-auto pr-1 text-xs">
            {weightItems.map((item) => (
              <div
                key={item.title}
                className="p-2.5 rounded-lg space-y-1.5"
                style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0 flex items-center gap-1.5">
                    <span className="font-medium truncate">{item.title}</span>
                    {item.rarity && (
                      <span
                        className="text-[10px] px-1.5 py-0.5 rounded shrink-0"
                        style={{ background: "var(--card)", color: "var(--text-3)" }}
                      >
                        {item.rarity}
                      </span>
                    )}
                    <span className="text-[10px] font-mono-code" style={{ color: "var(--text-3)" }}>
                      {item.tier}
                    </span>
                  </div>
                  <span className="font-mono-code tabular-nums shrink-0" style={{ color: "var(--accent)" }}>
                    {item.weight}
                  </span>
                </div>
                {item.description && (
                  <p className="text-[11px] line-clamp-1" style={{ color: "var(--text-3)" }}>
                    {item.description}
                  </p>
                )}
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={item.weight}
                  onChange={(e) =>
                    void updateWeight(rightTab, item.title, Number(e.target.value))
                  }
                  className="w-full accent-amber-500 cursor-pointer"
                />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
