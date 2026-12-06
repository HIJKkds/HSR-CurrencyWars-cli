// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { StudioPage } from "./StudioPage";
import { studioApi } from "../services/studioApi";
import { useAppStore } from "../store/appStore";

vi.mock("../services/studioApi", () => ({
  studioApi: {
    getBootstrap: vi.fn(),
    getModuleConfig: vi.fn(),
    saveModuleConfig: vi.fn(),
    downloadExportZip: vi.fn(),
    getRoleClassifications: vi.fn(),
    saveRoleClassifications: vi.fn(),
    getBondClassifications: vi.fn(),
    saveBondClassifications: vi.fn(),
    getWeights: vi.fn(),
    saveWeights: vi.fn(),
    getEquipmentData: vi.fn(),
    saveCharacterEquipment: vi.fn(),
    saveEquipmentWeights: vi.fn(),
    getSpecialRuleNotes: vi.fn(),
    saveSpecialRuleNotes: vi.fn(),
    exportSpecialRuleNotesMd: vi.fn(),
  },
}));

describe("StudioPage (unified native Data Studio)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useAppStore.setState({ activeTab: "studio", studioSubTab: "account_profile" });
    vi.mocked(studioApi.getBootstrap).mockResolvedValue({
      characters: [{ name: "景元", cost: 2, position: "前排", base_score: 100, bonds: ["仙舟舰队"] }],
      bonds: [{ name: "仙舟舰队", type: "阵营", base_weight: 1.0 }],
      equipment: [{ name: "火力风暴潮", category: "进阶装备", description: "", source: "", weight: 1.0 }],
      environment_titles: [],
      strategy_titles: [],
      gallery_files: { characters: [], characters_low: [], items: [] },
      counts: { account_profile: 0, characters: 1, equipment: 1, aliases: 0, partners: 0, stages: 0, halos: 0, tea_break: 0, special_multi: 0, dreamweave: 0, overrides: 0 },
    });
    vi.mocked(studioApi.getModuleConfig).mockResolvedValue({
      enabled: true,
      high_eidolon_threshold: 2,
      characters: {},
    });
    vi.mocked(studioApi.saveModuleConfig).mockResolvedValue({ count: 1 });
    vi.mocked(studioApi.getRoleClassifications).mockResolvedValue({
      valid_types: ["主c", "辅助", "生存"],
      characters: [{ name: "景元", cost: 2, position: "前排", multi_bonds: ["仙舟舰队"] }],
      roles: { 景元: ["主c"] },
    });
  });

  afterEach(() => {
    cleanup();
  });

  it("loads account_profile by default, adds a quick-add character, and saves", async () => {
    render(<StudioPage />);
    await waitFor(() => expect(screen.getByText("全局开关与高星魂阈值")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: "+ 景元" }));
    await waitFor(() => expect(screen.getByText("有未保存修改")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /保存当前页/ }));
    await waitFor(() => expect(studioApi.saveModuleConfig).toHaveBeenCalledWith("account_profile", expect.objectContaining({
      enabled: true,
      characters: expect.objectContaining({
        景元: expect.objectContaining({ owned: true, qiyuan_eidolon: true }),
      }),
    })));
  });

  it("switches natively to role_classifier workbench without external browser links", async () => {
    render(<StudioPage />);
    await waitFor(() => expect(screen.getByText("全局开关与高星魂阈值")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /角色职责分类/ }));
    await waitFor(() => expect(screen.getByText("角色职责多选分类")).toBeTruthy());
    expect(studioApi.getRoleClassifications).toHaveBeenCalledTimes(1);
  });
});
