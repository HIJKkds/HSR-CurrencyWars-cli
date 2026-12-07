import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Download, RefreshCw, Save } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { Button, EmptyState } from "../components/ui";
import { studioApi } from "../services/studioApi";
import { useAppStore } from "../store/appStore";
import type {
  AccountProfileConfig,
  AliasesConfig,
  BondClassificationsData,
  DreamweaveConfig,
  HalosConfig,
  OverridesConfig,
  PartnersConfig,
  RoleClassificationsData,
  SpecialMultiConfig,
  SpecialRuleNotesData,
  StagesConfig,
  StudioBootstrap,
  StudioTabId,
  TeaBreakConfig,
  WeightsData,
} from "../types/studio";
import { formatError } from "../utils/format";
import { AccountProfileEditor } from "./studio/AccountProfileEditor";
import { AliasesEditor, PartnersEditor, StagesEditor } from "./studio/AliasesPartnersStagesEditors";
import { BondClassifierEditor, RoleClassifierEditor } from "./studio/ClassifiersEditors";
import { EquipmentEditor, type EquipmentEditorState } from "./studio/EquipmentEditor";
import { HalosEditor, TeaBreakEditor } from "./studio/HalosTeaBreakEditors";
import { SpecialMultiEditor, OverridesEditor } from "./studio/SpecialMultiOverridesEditors";
import { SpecialRulesEditor } from "./studio/SpecialRulesEditor";
import { WeightsEditor } from "./studio/WeightsEditor";

interface NavItemMeta {
  id: StudioTabId;
  label: string;
  desc: string;
  group: "核心调参" | "分类与笔记" | "底层数据表";
}

const NAV_ITEMS: NavItemMeta[] = [
  {
    id: "account_profile",
    label: "账号星魂 / 奇缘",
    desc: "配置个人账号本体、星魂等级 (0-6) 与奇缘星魂，保存后即时生效于 58 维模型推理与 Agent 决策。",
    group: "核心调参",
  },
  {
    id: "weights",
    label: "角色 / 羁绊权重",
    desc: "调整角色抓取基础分与羁绊基础权重，原子合并写回权威 SSOT 数据表。",
    group: "核心调参",
  },
  {
    id: "equipment",
    label: "角色配装与装备权",
    desc: "定制各角色最优 Top-6 进阶装备顺位、基础/进阶装备全局权重与 8×8 合成树速查。",
    group: "核心调参",
  },
  {
    id: "role_classifier",
    label: "角色职责分类",
    desc: "不互斥多选标注【主c】【辅助】【生存】，对局内自动保障三职责完备。",
    group: "分类与笔记",
  },
  {
    id: "bond_classifier",
    label: "羁绊定位分类",
    desc: "标注【主攻】【辅助】【陷阱】羁绊，实时检视主攻与辅助羁绊的交叉角色。",
    group: "分类与笔记",
  },
  {
    id: "special_rules",
    label: "特殊规则笔记",
    desc: "用自然语言记录期望打法、禁忌或优先级，支持自动保存与导出 Markdown 清单。",
    group: "分类与笔记",
  },
  {
    id: "aliases",
    label: "模板库别名映射",
    desc: "为角色和装备配置英文/拼音模板文件名别名，保存时自动同步到 data/ 与图库目录。",
    group: "底层数据表",
  },
  {
    id: "partners",
    label: "奇遇伙伴与留牌",
    desc: "维护奇遇伙伴变体识别关键词、策略倾向，以及 season_rules.yaml 默认高费辅助留牌名单。",
    group: "底层数据表",
  },
  {
    id: "stages",
    label: "阶段节点调度",
    desc: "可视化标记三位面补给、首领与遭遇回合号，辅助状态机准确分流。",
    group: "底层数据表",
  },
  {
    id: "halos",
    label: "主角光环权重",
    desc: "配置各主角光环梯度、权重与适配角色/羁绊，决定直选或刷新阈值。",
    group: "底层数据表",
  },
  {
    id: "tea_break",
    label: "幕间茶歇选项",
    desc: "配置幕间茶歇选项权重、分位面权重及血量/金币/羁绊动态调权规则。",
    group: "底层数据表",
  },
  {
    id: "special_multi",
    label: "列车商店与织梦",
    desc: "配置列车商店商品价格/权重、忽略面板关键词以及梦境交织单角色权重。",
    group: "底层数据表",
  },
  {
    id: "overrides",
    label: "特殊替代规则",
    desc: "针对特定伙伴或投资环境覆盖经济留钱、利息上限、目标等级及优先/禁买角色。",
    group: "底层数据表",
  },
];

const NAV_GROUPS: Array<NavItemMeta["group"]> = ["核心调参", "分类与笔记", "底层数据表"];

const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v)) as T;

export function StudioPage() {
  const { studioSubTab, setStudioSubTab, showToast } = useAppStore(
    useShallow((s) => ({ studioSubTab: s.studioSubTab, setStudioSubTab: s.setStudioSubTab, showToast: s.showToast })),
  );

  const [bootstrap, setBootstrap] = useState<StudioBootstrap | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [dirtyTabs, setDirtyTabs] = useState<Set<StudioTabId>>(() => new Set());
  const [specialRulesAutosave, setSpecialRulesAutosave] = useState(true);

  // Per-tab cached configs
  const [accountProfile, setAccountProfile] = useState<AccountProfileConfig | null>(null);
  const [aliases, setAliases] = useState<AliasesConfig | null>(null);
  const [partners, setPartners] = useState<PartnersConfig | null>(null);
  const [stages, setStages] = useState<StagesConfig | null>(null);
  const [halos, setHalos] = useState<HalosConfig | null>(null);
  const [teaBreak, setTeaBreak] = useState<TeaBreakConfig | null>(null);
  const [specialMulti, setSpecialMulti] = useState<SpecialMultiConfig | null>(null);
  const [dreamweave, setDreamweave] = useState<DreamweaveConfig | null>(null);
  const [overrides, setOverrides] = useState<OverridesConfig | null>(null);
  const [weightsData, setWeightsData] = useState<WeightsData | null>(null);
  const [equipmentState, setEquipmentState] = useState<EquipmentEditorState | null>(null);
  const [roleClassData, setRoleClassData] = useState<RoleClassificationsData | null>(null);
  const [bondClassData, setBondClassData] = useState<BondClassificationsData | null>(null);
  const [specialRulesData, setSpecialRulesData] = useState<SpecialRuleNotesData | null>(null);

  const autosaveTimerRef = useRef<number | null>(null);
  const specialRulesRef = useRef<SpecialRuleNotesData | null>(null);
  specialRulesRef.current = specialRulesData;

  const markDirty = useCallback((tab: StudioTabId) => {
    setDirtyTabs((prev) => {
      if (prev.has(tab)) return prev;
      const next = new Set(prev);
      next.add(tab);
      return next;
    });
  }, []);

  const clearDirty = useCallback((tab: StudioTabId) => {
    setDirtyTabs((prev) => {
      if (!prev.has(tab)) return prev;
      const next = new Set(prev);
      next.delete(tab);
      return next;
    });
  }, []);

  const loadBootstrap = useCallback(async () => {
    const b = await studioApi.getBootstrap();
    setBootstrap(b);
    return b;
  }, []);

  const loadTabData = useCallback(
    async (tab: StudioTabId, force = false) => {
      setLoading(true);
      setErrorText(null);
      try {
        if (!bootstrap || force) {
          await loadBootstrap();
        }
        if (tab === "account_profile" && (force || !accountProfile)) {
          setAccountProfile(await studioApi.getModuleConfig<AccountProfileConfig>("account_profile"));
        } else if (tab === "aliases" && (force || !aliases)) {
          setAliases(await studioApi.getModuleConfig<AliasesConfig>("aliases"));
        } else if (tab === "partners" && (force || !partners)) {
          setPartners(await studioApi.getModuleConfig<PartnersConfig>("partners"));
        } else if (tab === "stages" && (force || !stages)) {
          setStages(await studioApi.getModuleConfig<StagesConfig>("stages"));
        } else if (tab === "halos" && (force || !halos)) {
          setHalos(await studioApi.getModuleConfig<HalosConfig>("halos"));
        } else if (tab === "tea_break" && (force || !teaBreak)) {
          setTeaBreak(await studioApi.getModuleConfig<TeaBreakConfig>("tea_break"));
        } else if (tab === "special_multi" && (force || !specialMulti || !dreamweave)) {
          const [sm, dw] = await Promise.all([
            studioApi.getModuleConfig<SpecialMultiConfig>("special_multi"),
            studioApi.getModuleConfig<DreamweaveConfig>("dreamweave"),
          ]);
          setSpecialMulti(sm);
          setDreamweave(dw);
        } else if (tab === "overrides" && (force || !overrides)) {
          setOverrides(await studioApi.getModuleConfig<OverridesConfig>("overrides"));
        } else if (tab === "weights" && (force || !weightsData)) {
          setWeightsData(await studioApi.getWeights());
        } else if (tab === "equipment" && (force || !equipmentState)) {
          const resp = await studioApi.getEquipmentData();
          const normChars = (resp.characters || []).map((c) => {
            const multi = (c.multi_bonds || []).map((b) => (typeof b === "object" ? b.name : b)).filter(Boolean);
            const single = c.single_bond ? [typeof c.single_bond === "object" ? c.single_bond.name : c.single_bond].filter(Boolean) : [];
            return { ...c, bonds: [...multi, ...single] };
          });
          const tree = resp.synthesis_tree || {};
          const eqWeights: Record<string, number> = {};
          Object.keys(tree.base_items || {}).forEach((k) => {
            eqWeights[k] = 1.0;
          });
          Object.keys(tree.advanced_items || {}).forEach((k) => {
            eqWeights[k] = 1.0;
          });
          (resp.equipment || []).forEach((it) => {
            if (it.name && typeof it.weight === "number") eqWeights[it.name] = it.weight;
          });
          setEquipmentState({
            characters: normChars,
            character_equipment: resp.character_equipment || {},
            baseline_character_equipment: clone(resp.character_equipment || {}),
            equipment_weights: eqWeights,
            baseline_equipment_weights: clone(eqWeights),
            synthesis_tree: tree,
          });
        } else if (tab === "role_classifier" && (force || !roleClassData)) {
          setRoleClassData(await studioApi.getRoleClassifications());
        } else if (tab === "bond_classifier" && (force || !bondClassData)) {
          setBondClassData(await studioApi.getBondClassifications());
        } else if (tab === "special_rules" && (force || !specialRulesData)) {
          setSpecialRulesData(await studioApi.getSpecialRuleNotes());
        }
      } catch (e) {
        const msg = formatError(e, "加载配置失败");
        setErrorText(msg);
        showToast(msg);
      } finally {
        setLoading(false);
      }
    },
    [
      bootstrap,
      loadBootstrap,
      accountProfile,
      aliases,
      partners,
      stages,
      halos,
      teaBreak,
      specialMulti,
      dreamweave,
      overrides,
      weightsData,
      equipmentState,
      roleClassData,
      bondClassData,
      specialRulesData,
      showToast,
    ],
  );

  useEffect(() => {
    void loadTabData(studioSubTab, false);
  }, [studioSubTab, loadTabData]);

  const saveSpecialRules = useCallback(
    async (silent = false) => {
      const cur = specialRulesRef.current;
      if (!cur) return;
      if (autosaveTimerRef.current !== null) {
        window.clearTimeout(autosaveTimerRef.current);
        autosaveTimerRef.current = null;
      }
      const res = await studioApi.saveSpecialRuleNotes({ items: cur.notes, custom_rules: cur.custom_rules });
      setSpecialRulesData((prev) => (prev ? { ...prev, notes: res.items || prev.notes, custom_rules: res.custom_rules || prev.custom_rules } : prev));
      clearDirty("special_rules");
      showToast(silent ? `已自动保存笔记 (${res.pending_count} 条待同步)` : `保存成功：共 ${res.saved_count} 条，待同步 ${res.pending_count} 条`);
    },
    [clearDirty, showToast],
  );

  const saveActiveTab = useCallback(async () => {
    if (saving) return;
    setSaving(true);
    try {
      const tab = studioSubTab;
      if (tab === "account_profile" && accountProfile) {
        await studioApi.saveModuleConfig("account_profile", accountProfile as unknown as Record<string, unknown>);
      } else if (tab === "aliases" && aliases) {
        await studioApi.saveModuleConfig("aliases", aliases as unknown as Record<string, unknown>);
      } else if (tab === "partners" && partners) {
        await studioApi.saveModuleConfig("partners", partners as unknown as Record<string, unknown>);
      } else if (tab === "stages" && stages) {
        await studioApi.saveModuleConfig("stages", stages as unknown as Record<string, unknown>);
      } else if (tab === "halos" && halos) {
        await studioApi.saveModuleConfig("halos", halos as unknown as Record<string, unknown>);
      } else if (tab === "tea_break" && teaBreak) {
        await studioApi.saveModuleConfig("tea_break", teaBreak as unknown as Record<string, unknown>);
      } else if (tab === "special_multi" && specialMulti && dreamweave) {
        await studioApi.saveModuleConfig("special_multi", specialMulti as unknown as Record<string, unknown>);
        await studioApi.saveModuleConfig("dreamweave", dreamweave as unknown as Record<string, unknown>);
      } else if (tab === "overrides" && overrides) {
        await studioApi.saveModuleConfig("overrides", overrides as unknown as Record<string, unknown>);
      } else if (tab === "weights" && weightsData) {
        await studioApi.saveWeights({ characters: weightsData.characters, bonds: weightsData.bonds });
      } else if (tab === "equipment" && equipmentState) {
        await studioApi.saveCharacterEquipment(equipmentState.character_equipment);
        await studioApi.saveEquipmentWeights(equipmentState.equipment_weights);
      } else if (tab === "role_classifier" && roleClassData) {
        await studioApi.saveRoleClassifications(roleClassData.roles);
      } else if (tab === "bond_classifier" && bondClassData) {
        await studioApi.saveBondClassifications(bondClassData.classifications);
      } else if (tab === "special_rules") {
        await saveSpecialRules(false);
        setSaving(false);
        return;
      } else {
        setSaving(false);
        return;
      }
      clearDirty(tab);
      await loadBootstrap().catch(() => null);
      showToast("已安全保存到本地配置文件并同步缓存");
    } catch (e) {
      showToast(formatError(e, "保存失败"));
    } finally {
      setSaving(false);
    }
  }, [
    saving,
    studioSubTab,
    accountProfile,
    aliases,
    partners,
    stages,
    halos,
    teaBreak,
    specialMulti,
    dreamweave,
    overrides,
    weightsData,
    equipmentState,
    roleClassData,
    bondClassData,
    saveSpecialRules,
    clearDirty,
    loadBootstrap,
    showToast,
  ]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        void saveActiveTab();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [saveActiveTab]);

  const saveSpecialRulesRef = useRef(saveSpecialRules);
  saveSpecialRulesRef.current = saveSpecialRules;

  useEffect(
    () => () => {
      if (autosaveTimerRef.current !== null) {
        window.clearTimeout(autosaveTimerRef.current);
        autosaveTimerRef.current = null;
        void saveSpecialRulesRef.current(true).catch(() => {});
      }
    },
    [],
  );

  const handleSpecialRulesChange = (next: SpecialRuleNotesData) => {
    setSpecialRulesData(next);
    specialRulesRef.current = next;
    markDirty("special_rules");
    if (specialRulesAutosave) {
      if (autosaveTimerRef.current !== null) window.clearTimeout(autosaveTimerRef.current);
      autosaveTimerRef.current = window.setTimeout(() => {
        void saveSpecialRules(true).catch((e) => showToast(formatError(e, "自动保存失败")));
      }, 800);
    }
  };

  const handleReloadCurrent = async () => {
    if (autosaveTimerRef.current !== null) {
      window.clearTimeout(autosaveTimerRef.current);
      autosaveTimerRef.current = null;
    }
    clearDirty(studioSubTab);
    await loadTabData(studioSubTab, true);
    showToast("已重新读取本地数据库最新内容");
  };

  const handleExportZip = async () => {
    try {
      await studioApi.downloadExportZip();
      showToast("已导出配置备份 ZIP");
    } catch (e) {
      showToast(formatError(e, "导出备份失败"));
    }
  };

  const activeMeta = useMemo(() => NAV_ITEMS.find((i) => i.id === studioSubTab) || NAV_ITEMS[0], [studioSubTab]);
  const allCharNames = useMemo(() => (bootstrap?.characters || []).map((c) => c.name), [bootstrap]);
  const allBondNames = useMemo(() => (bootstrap?.bonds || []).map((b) => b.name), [bootstrap]);
  const allEnvTitles = useMemo(() => bootstrap?.environment_titles || [], [bootstrap]);

  const badgeCount = (id: StudioTabId): number | null => {
    const c = bootstrap?.counts;
    if (!c) return null;
    if (id === "account_profile") return c.account_profile ?? 0;
    if (id === "weights") return c.characters ?? 0;
    if (id === "equipment") return c.equipment ?? 0;
    if (id === "aliases") return c.aliases ?? 0;
    if (id === "partners") return c.partners ?? 0;
    if (id === "stages") return c.stages ?? 0;
    if (id === "halos") return c.halos ?? 0;
    if (id === "tea_break") return c.tea_break ?? 0;
    if (id === "special_multi") return (c.special_multi ?? 0) + (c.dreamweave ?? 0);
    if (id === "overrides") return c.overrides ?? 0;
    return null;
  };

  const isDirty = dirtyTabs.has(studioSubTab);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
      <aside className="lg:col-span-3 xl:col-span-2 surface-card p-2 space-y-3 lg:sticky lg:top-0">
        {NAV_GROUPS.map((group) => (
          <div key={group} className="space-y-0.5">
            <div className="px-2 py-1 text-[10.5px] font-medium text-fg-3 uppercase tracking-wider">{group}</div>
            {NAV_ITEMS.filter((item) => item.group === group).map((item) => {
              const active = item.id === studioSubTab;
              const dirty = dirtyTabs.has(item.id);
              const cnt = badgeCount(item.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setStudioSubTab(item.id)}
                  className="w-full px-2.5 py-1.5 rounded-md text-left text-[12px] flex items-center justify-between gap-1.5 transition-colors cursor-pointer"
                  style={{
                    background: active ? "var(--accent-soft)" : "transparent",
                    color: active ? "var(--accent)" : "var(--text-2)",
                    border: `1px solid ${active ? "var(--accent-line)" : "transparent"}`,
                  }}
                >
                  <span className="inline-flex items-center gap-1.5 min-w-0">
                    {dirty && <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: "var(--warn)" }} title="有未保存修改" />}
                    <span className="truncate">{item.label}</span>
                  </span>
                  {cnt !== null && <span className="text-[10.5px] font-mono-code text-fg-3 shrink-0">{cnt}</span>}
                </button>
              );
            })}
          </div>
        ))}
        <div className="pt-2 border-t border-line">
          <Button variant="secondary" size="sm" icon={<Download className="w-3 h-3" />} onClick={() => void handleExportZip()} className="w-full justify-center">
            导出配置备份 (ZIP)
          </Button>
        </div>
      </aside>

      <section className="lg:col-span-9 xl:col-span-10 space-y-3 min-w-0">
        <header className="surface-card px-4 py-3 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-10">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-[15px] font-semibold text-fg">{activeMeta.label}</h1>
              {isDirty && (
                <span className="px-2 py-0.5 rounded-full text-[10.5px] font-medium" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>
                  有未保存修改
                </span>
              )}
            </div>
            <p className="text-[11.5px] text-fg-3 mt-0.5">{activeMeta.desc}</p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button variant="secondary" size="sm" icon={<RefreshCw className="w-3 h-3" />} disabled={loading} onClick={() => void handleReloadCurrent()}>
              刷新数据
            </Button>
            <Button
              variant={isDirty ? "primary" : "secondary"}
              size="sm"
              icon={<Save className="w-3 h-3" />}
              kbd="Ctrl+S"
              disabled={saving || loading || !isDirty}
              onClick={() => void saveActiveTab()}
            >
              {saving ? "保存中…" : isDirty ? "保存当前页" : "已保存"}
            </Button>
          </div>
        </header>

        {errorText ? (
          <EmptyState title="加载失败" hint={errorText} />
        ) : loading && !bootstrap ? (
          <EmptyState title="正在读取本地数据库…" />
        ) : (
          <>
            {studioSubTab === "account_profile" && accountProfile && (
              <AccountProfileEditor
                config={accountProfile}
                allCharacterNames={allCharNames}
                onChange={(next) => {
                  setAccountProfile(next);
                  markDirty("account_profile");
                }}
              />
            )}
            {studioSubTab === "weights" && weightsData && (
              <WeightsEditor
                data={weightsData}
                onChange={(next) => {
                  setWeightsData(next);
                  markDirty("weights");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "equipment" && equipmentState && (
              <EquipmentEditor
                state={equipmentState}
                onChange={(next) => {
                  setEquipmentState(next);
                  markDirty("equipment");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "role_classifier" && roleClassData && (
              <RoleClassifierEditor
                data={roleClassData}
                onChange={(next) => {
                  setRoleClassData(next);
                  markDirty("role_classifier");
                }}
              />
            )}
            {studioSubTab === "bond_classifier" && bondClassData && (
              <BondClassifierEditor
                data={bondClassData}
                onChange={(next) => {
                  setBondClassData(next);
                  markDirty("bond_classifier");
                }}
              />
            )}
            {studioSubTab === "special_rules" && specialRulesData && (
              <SpecialRulesEditor
                data={specialRulesData}
                autosave={specialRulesAutosave}
                onToggleAutosave={setSpecialRulesAutosave}
                onChange={handleSpecialRulesChange}
                onSaveNow={saveSpecialRules}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "aliases" && bootstrap && aliases && (
              <AliasesEditor
                bootstrap={bootstrap}
                config={aliases}
                onChange={(next) => {
                  setAliases(next);
                  markDirty("aliases");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "partners" && partners && (
              <PartnersEditor
                config={partners}
                allCharacterNames={allCharNames}
                onChange={(next) => {
                  setPartners(next);
                  markDirty("partners");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "stages" && stages && (
              <StagesEditor
                config={stages}
                onChange={(next) => {
                  setStages(next);
                  markDirty("stages");
                }}
              />
            )}
            {studioSubTab === "halos" && halos && (
              <HalosEditor
                config={halos}
                allCharacterNames={allCharNames}
                allBondNames={allBondNames}
                onChange={(next) => {
                  setHalos(next);
                  markDirty("halos");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "tea_break" && teaBreak && (
              <TeaBreakEditor
                config={teaBreak}
                allBondNames={allBondNames}
                onChange={(next) => {
                  setTeaBreak(next);
                  markDirty("tea_break");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "special_multi" && specialMulti && dreamweave && (
              <SpecialMultiEditor
                specialMulti={specialMulti}
                dreamweave={dreamweave}
                allCharacterNames={allCharNames}
                onChangeSpecialMulti={(next) => {
                  setSpecialMulti(next);
                  markDirty("special_multi");
                }}
                onChangeDreamweave={(next) => {
                  setDreamweave(next);
                  markDirty("special_multi");
                }}
                onNotify={showToast}
              />
            )}
            {studioSubTab === "overrides" && overrides && (
              <OverridesEditor
                config={overrides}
                allCharacterNames={allCharNames}
                allEnvironmentTitles={allEnvTitles}
                onChange={(next) => {
                  setOverrides(next);
                  markDirty("overrides");
                }}
              />
            )}
          </>
        )}
      </section>
    </div>
  );
}
