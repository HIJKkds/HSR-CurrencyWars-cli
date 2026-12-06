import type {
  BondClassificationsData,
  CharacterEquipmentEntry,
  CustomSpecialRule,
  EquipmentDataResponse,
  RoleClassificationsData,
  SpecialRuleNote,
  SpecialRuleNotesData,
  StudioBootstrap,
  WeightsData,
} from "../types/studio";
import { apiClient } from "./apiClient";
import { isTauriEnv } from "./tauriBridge";

interface StudioResponseBase {
  success?: boolean;
  error?: string;
}

function assertOk<T extends StudioResponseBase>(res: T, fallback: string): T {
  if (res && res.success === false) {
    throw new Error(res.error || fallback);
  }
  return res;
}

export const studioApi = {
  async getBootstrap(): Promise<StudioBootstrap> {
    return assertOk(await apiClient.request<StudioBootstrap>("/api/studio/bootstrap"), "加载配置总览失败");
  },

  async getModuleConfig<T>(module: string): Promise<T> {
    const res = assertOk(
      await apiClient.request<StudioResponseBase & { data: T }>(`/api/studio/config/${encodeURIComponent(module)}`),
      `加载模块 ${module} 失败`,
    );
    return res.data;
  },

  async saveModuleConfig<T extends Record<string, unknown>>(module: string, payload: T): Promise<{ count?: number }> {
    return assertOk(
      await apiClient.request<StudioResponseBase & { count?: number }>(`/api/studio/config/${encodeURIComponent(module)}`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
      `保存模块 ${module} 失败`,
    );
  },

  async downloadExportZip(): Promise<void> {
    if (isTauriEnv()) await apiClient.syncAuthToken();
    const token = apiClient.getCurrentAuthToken();
    const resp = await fetch(`${apiClient.baseUrl}/api/studio/export_zip`, {
      headers: token ? { "X-CW-Token": token } : {},
    });
    if (!resp.ok) throw new Error(`导出备份失败 (${resp.status})`);
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[-:T]/g, "").slice(0, 14);
    a.href = url;
    a.download = `currency_war_config_${stamp}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  },

  async getRoleClassifications(): Promise<RoleClassificationsData> {
    return assertOk(
      await apiClient.request<StudioResponseBase & RoleClassificationsData>("/api/role-classifications"),
      "加载角色职责分类失败",
    );
  },

  async saveRoleClassifications(roles: Record<string, string[]>): Promise<{ count: number }> {
    return assertOk(
      await apiClient.request<StudioResponseBase & { count: number }>("/api/role-classifications", {
        method: "POST",
        body: JSON.stringify({ roles }),
      }),
      "保存角色职责分类失败",
    );
  },

  async getBondClassifications(): Promise<BondClassificationsData> {
    return assertOk(
      await apiClient.request<StudioResponseBase & BondClassificationsData>("/api/bond-classifications"),
      "加载羁绊定位分类失败",
    );
  },

  async saveBondClassifications(bonds: Record<string, string[]>): Promise<{ count: number }> {
    return assertOk(
      await apiClient.request<StudioResponseBase & { count: number }>("/api/bond-classifications", {
        method: "POST",
        body: JSON.stringify({ bonds }),
      }),
      "保存羁绊定位分类失败",
    );
  },

  async getWeights(): Promise<WeightsData> {
    return assertOk(await apiClient.request<StudioResponseBase & WeightsData>("/api/weights"), "加载权重数据失败");
  },

  async saveWeights(payload: { characters: unknown[]; bonds: unknown[] }): Promise<{ merged?: Record<string, number> }> {
    return assertOk(
      await apiClient.request<StudioResponseBase & { merged?: Record<string, number> }>("/api/save_weights", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
      "保存角色与羁绊权重失败",
    );
  },

  async getEquipmentData(): Promise<EquipmentDataResponse> {
    return assertOk(await apiClient.request<StudioResponseBase & EquipmentDataResponse>("/api/equipment"), "加载装备数据失败");
  },

  async saveCharacterEquipment(data: Record<string, CharacterEquipmentEntry>): Promise<{ count?: number }> {
    return assertOk(
      await apiClient.request<StudioResponseBase & { count?: number }>("/api/save_character_equipment", {
        method: "POST",
        body: JSON.stringify(data),
      }),
      "保存角色最优装备失败",
    );
  },

  async saveEquipmentWeights(weights: Record<string, number>): Promise<{ count?: number }> {
    return assertOk(
      await apiClient.request<StudioResponseBase & { count?: number }>("/api/save_equipment_weights", {
        method: "POST",
        body: JSON.stringify(weights),
      }),
      "保存装备权重失败",
    );
  },

  async getSpecialRuleNotes(): Promise<SpecialRuleNotesData> {
    return assertOk(
      await apiClient.request<StudioResponseBase & SpecialRuleNotesData>("/api/special-rule-notes"),
      "加载特殊规则笔记失败",
    );
  },

  async saveSpecialRuleNotes(payload: {
    items: Record<string, SpecialRuleNote>;
    custom_rules: CustomSpecialRule[];
  }): Promise<{ saved_count: number; pending_count: number; items: Record<string, SpecialRuleNote>; custom_rules: CustomSpecialRule[] }> {
    return assertOk(
      await apiClient.request<
        StudioResponseBase & {
          saved_count: number;
          pending_count: number;
          items: Record<string, SpecialRuleNote>;
          custom_rules: CustomSpecialRule[];
        }
      >("/api/special-rule-notes", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
      "保存特殊规则笔记失败",
    );
  },

  async exportSpecialRuleNotesMd(): Promise<string> {
    const res = assertOk(
      await apiClient.request<StudioResponseBase & { markdown: string }>("/api/special-rule-notes/export-md"),
      "生成 Markdown 清单失败",
    );
    return res.markdown || "";
  },
};
