export type StudioTabId =
  | "account_profile"
  | "weights"
  | "equipment"
  | "role_classifier"
  | "bond_classifier"
  | "special_rules"
  | "aliases"
  | "partners"
  | "stages"
  | "halos"
  | "tea_break"
  | "special_multi"
  | "overrides";

export interface StudioBootstrapCharacter {
  name: string;
  cost: number;
  position: string;
  base_score: number;
  bonds: string[];
}

export interface StudioBootstrapBond {
  name: string;
  type: string;
  base_weight: number;
}

export interface StudioBootstrapEquipment {
  name: string;
  category: string;
  description: string;
  source: string;
  weight: number;
}

export interface StudioBootstrap {
  success?: boolean;
  characters: StudioBootstrapCharacter[];
  bonds: StudioBootstrapBond[];
  equipment: StudioBootstrapEquipment[];
  environment_titles: string[];
  strategy_titles: string[];
  gallery_files: {
    characters: string[];
    characters_low: string[];
    items: string[];
  };
  counts: Record<string, number>;
}

export interface AliasesConfig {
  alias_to_canonical: Record<string, string>;
}

export interface PartnerVariantEntry {
  partner_name: string;
  display_label: string;
  effect_keywords: string[];
  decision_profile: string;
  notes: string;
}

export interface PartnersConfig {
  partner_variants: {
    schema_version?: string;
    by_variant_id: Record<string, PartnerVariantEntry>;
  };
  season_partners: Record<string, unknown>;
  high_cost_support_roles: string[];
}

export interface StagesConfig {
  schema_version?: string;
  supply_stages: string[];
  boss_stages: string[];
  encounter_stages: string[];
}

export interface HaloEntry {
  halo_id?: string;
  tier: string;
  weight: number;
  suitable_roles: string[];
  suitable_bonds: string[];
  description?: string;
  notes?: string;
}

export interface HalosConfig {
  schema_version?: string;
  type?: string;
  default_satisfactory_weight: number;
  total_count?: number;
  by_title: Record<string, HaloEntry>;
}

export interface TeaBreakStateRules {
  low_hp_threshold?: number;
  low_hp_bonus?: number;
  high_gold_threshold?: number;
  high_gold_bonus?: number;
  low_gold_threshold?: number;
  low_gold_bonus?: number;
  preferred_bonds?: string[];
  preferred_bond_bonus?: number;
}

export interface TeaBreakEntry {
  weight: number;
  aliases?: string[];
  partner?: string;
  stage_weights?: Record<string, number>;
  state_rules?: TeaBreakStateRules;
  description?: string;
  notes?: string;
}

export interface TeaBreakConfig {
  schema_version?: string;
  confirm_x_ratio: number;
  zero_btn_fallback_frames: number;
  return_base_weight: number;
  default_option_weight: number;
  return_keywords?: string[];
  confirm_keywords?: string[];
  advance_keywords?: string[];
  by_option: Record<string, TeaBreakEntry>;
}

export interface TrainShopEntry {
  price: number;
  weight: number;
  aliases?: string[];
  description?: string;
  notes?: string;
}

export interface SpecialMultiConfig {
  schema_version?: string;
  train_shop: {
    trigger_keywords?: string[];
    by_title: Record<string, TrainShopEntry>;
  };
  equipment_overrides?: { by_title?: Record<string, unknown> };
  ignored_panels: { keywords: string[] };
  danheng_bond_select?: { candidate_bonds?: string[]; by_bond?: Record<string, unknown> };
}

export interface DreamweaveConfig {
  schema_version?: string;
  emblem_keywords?: string[];
  default_unlisted_weight?: number;
  by_role: Record<string, { weight: number; notes?: string }>;
}

export interface OverrideRule {
  rule_id: string;
  enabled: boolean;
  priority: number;
  when: {
    partner_names?: string[];
    environments?: string[];
    stages?: string[];
    [key: string]: unknown;
  };
  overrides: {
    gold_floor_override?: number | null;
    interest_cap_override?: number | null;
    target_level_override?: number | null;
    preferred_roles?: string[];
    forbidden_roles?: string[];
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface OverridesConfig {
  schema_version?: string;
  rules: OverrideRule[];
}

export interface AccountRoleStatus {
  owned: boolean;
  eidolon: number;
  qiyuan_eidolon: boolean;
  signature_lightcone: boolean;
  investment_score: number;
}

export interface AccountProfileConfig {
  schema_version?: string;
  enabled: boolean;
  high_eidolon_threshold: number;
  default_unowned_transition_multiplier?: number;
  default_owned_multiplier?: number;
  characters: Record<string, AccountRoleStatus>;
}

export interface RoleClassifierCharacter {
  id?: string;
  name: string;
  cost: number;
  position?: string;
  base_score?: number;
  multi_bonds?: Array<string | { name: string }>;
  single_bond?: string | { name: string } | null;
  aliases?: string[];
}

export interface RoleClassificationsData {
  valid_types: string[];
  characters: RoleClassifierCharacter[];
  roles: Record<string, string[]>;
}

export interface BondClassifierBond {
  id?: string;
  name: string;
  type?: string;
  category?: string;
  base_weight?: number;
  breakpoints?: number[];
  character_count?: number;
  characters?: Array<string | { name: string; cost?: number }>;
}

export interface BondClassificationsData {
  valid_types: string[];
  bonds: BondClassifierBond[];
  classifications: Record<string, string[]>;
}

export interface WeightsData {
  characters: RoleClassifierCharacter[];
  bonds: BondClassifierBond[];
  candidate_main_bonds: string[];
}

export interface EquipmentSynthesisTree {
  base_items?: Record<string, { name: string; description?: string; category?: string }>;
  advanced_items?: Record<string, { name: string; components?: string[]; description?: string; category?: string }>;
  synthesis_tree_by_base_item?: Record<string, Record<string, string>>;
}

export interface CharacterEquipmentEntry {
  id?: string;
  name?: string;
  position?: string;
  bonds?: string[];
  optimal_advanced_equipments: string[];
}

export interface EquipmentDataResponse {
  character_equipment: Record<string, CharacterEquipmentEntry>;
  equipment: Array<{ name: string; category?: string; description?: string; weight?: number }>;
  synthesis_tree: EquipmentSynthesisTree;
  characters: RoleClassifierCharacter[];
}

export interface SpecialRuleCatalogItem {
  category: "halo" | "environment" | "strategy" | "partner";
  item_id: string;
  title: string;
  tier: string;
  rarity: string;
  planes: string;
  official_description: string;
  has_system_rule: boolean;
  impact_level: string;
  system_notes: string;
  system_summary: string;
}

export interface SpecialRuleNote {
  category: string;
  item_id: string;
  title: string;
  natural_rule: string;
  status: "pending" | "applied" | "ignored";
  priority: "high" | "medium" | "low";
  updated_at?: string;
}

export interface CustomSpecialRule {
  id: string;
  scope: string;
  title: string;
  natural_rule: string;
  status: "pending" | "applied" | "ignored";
  priority: "high" | "medium" | "low";
  updated_at?: string;
}

export interface SpecialRuleNotesData {
  catalog: {
    halo: SpecialRuleCatalogItem[];
    environment: SpecialRuleCatalogItem[];
    strategy: SpecialRuleCatalogItem[];
    partner: SpecialRuleCatalogItem[];
  };
  notes: Record<string, SpecialRuleNote>;
  custom_rules: CustomSpecialRule[];
}
