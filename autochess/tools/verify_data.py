# -*- coding: utf-8 -*-
"""Season 2 数据一致性契约门禁：交叉校验 data/ 下的 SSOT / 分类库 / 权重 / 攻略产出。"""
from __future__ import annotations
import argparse, json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set
import yaml
from tools._common import DATA_DIR
SEASON_LABEL = "season_2"
EXPECTED_BOND_COUNT, EXPECTED_HALO_RULE_COUNT, EXPECTED_BOSS_COUNT, EXPECTED_LINEUP_COUNT, EXPECTED_PARTNER_COUNT = 29, 82, 22, 260, 11
EXPECTED_BASE_ITEM_COUNT, EXPECTED_ADVANCED_ITEM_COUNT, EXPECTED_EMBLEM_COUNT = 8, 36, 21
EXPECTED_EQUIPMENT_WEIGHT_COUNT = EXPECTED_BASE_ITEM_COUNT + EXPECTED_ADVANCED_ITEM_COUNT + EXPECTED_EMBLEM_COUNT
KNOWN_BWIKI_CHARACTER_ALIASES: Dict[str, str] = {"三月七": "三月七·巡猎", "开拓者": "开拓者·欢愉"}
_MIDDLE_DOTS = re.compile(r"[\u00b7\u2022\u30fb]"); DEFAULT_DATA_DIR = DATA_DIR
@dataclass
class CheckResult:
    name: str; errors: List[str] = field(default_factory=list); warnings: List[str] = field(default_factory=list); stats: Dict[str, Any] = field(default_factory=dict)
    @property
    def ok(self) -> bool: return not self.errors
    @property
    def strict_ok(self) -> bool: return not self.errors and not self.warnings
    def fail(self, message: str) -> "CheckResult": self.errors.append(message); return self
    def warn(self, message: str) -> "CheckResult": self.warnings.append(message); return self
    def to_dict(self) -> Dict[str, Any]: return {"name": self.name, "ok": self.ok, "strict_ok": self.strict_ok, "errors": list(self.errors), "warnings": list(self.warnings), "stats": dict(self.stats)}
@dataclass
class VerificationReport:
    data_dir: str; checks: List[CheckResult] = field(default_factory=list)
    @property
    def ok(self) -> bool: return all(check.ok for check in self.checks)
    @property
    def strict_ok(self) -> bool: return all(check.strict_ok for check in self.checks)
    @property
    def errors(self) -> List[str]: return [f"[{check.name}] {msg}" for check in self.checks for msg in check.errors]
    @property
    def warnings(self) -> List[str]: return [f"[{check.name}] {msg}" for check in self.checks for msg in check.warnings]
    def format_text(self, *, strict: bool = False) -> str:
        lines: List[str] = [f"数据一致性契约校验: {self.data_dir}"]
        for check in self.checks:
            lines.append(f"  [{'PASS' if check.strict_ok else 'WARN' if check.ok else 'FAIL'}] {check.name}")
            if check.stats: lines.append("         " + ", ".join(f"{k}={v}" for k, v in check.stats.items()))
            lines.extend(f"         ERROR   {msg}" for msg in check.errors)
            lines.extend(f"         WARNING {msg}" for msg in check.warnings)
        ok = self.strict_ok if strict else self.ok
        lines.append(f"结果: {'PASS' if ok else 'FAIL'} - {sum(1 for c in self.checks if c.strict_ok)}/{len(self.checks)} 项严格通过, {len(self.errors)} 个错误, {len(self.warnings)} 个警告{' (strict)' if strict else ''}")
        return "\n".join(lines)
    def to_dict(self) -> Dict[str, Any]: return {"data_dir": self.data_dir, "ok": self.ok, "strict_ok": self.strict_ok, "checks": [check.to_dict() for check in self.checks]}
class DataContractError(RuntimeError):
    """数据文件缺失 / 无法解析（归入对应 check 的 error）。"""
def _is_map(value: Any) -> bool: return isinstance(value, Mapping)
def _is_seq(value: Any) -> bool: return isinstance(value, Sequence) and not isinstance(value, (str, bytes))
def canonical_name(value: Any) -> str: return _MIDDLE_DOTS.sub("·", str(value or "").strip())
def _fail_if(result: CheckResult, guards: Sequence[Any]) -> Optional["CheckResult"]:
    bad = next((message for value, checker, message in guards if not checker(value)), None)
    return result.fail(bad) if bad else None
def _read_doc(path: Path, *, yaml_mode: bool = False) -> Any:
    if not path.is_file(): raise DataContractError(f"缺少数据文件: {path.name}")
    try: loaded = yaml.safe_load(path.read_text(encoding="utf-8")) if yaml_mode else json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc: raise DataContractError(f"{path.name} 不是合法 UTF-8: {exc}") from exc
    except yaml.YAMLError as exc: raise DataContractError(f"{path.name} YAML 解析失败: {exc}") from exc
    except json.JSONDecodeError as exc: raise DataContractError(f"{path.name} JSON 解析失败: {exc}") from exc
    return ({} if loaded is None else loaded) if yaml_mode else loaded
def _read_jsonl(path: Path) -> List[Any]:
    if not path.is_file(): raise DataContractError(f"缺少数据文件: {path.relative_to(path.parents[2]) if len(path.parents) > 2 else path.name}")
    records: List[Any] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip(): continue
        try: records.append(json.loads(line))
        except json.JSONDecodeError as exc: raise DataContractError(f"{path.name} 第 {lineno} 行 JSON 解析失败: {exc}") from exc
    return records
def _load(result: CheckResult, data_dir: Path, *names: str) -> Optional[List[Any]]:
    try: return [_read_jsonl(Path(data_dir) / n) if n.endswith(".jsonl") else _read_doc(Path(data_dir) / n, yaml_mode=True) if n.endswith((".yaml", ".yml")) else _read_doc(Path(data_dir) / n) for n in names]
    except DataContractError as exc: result.fail(str(exc)); return None
def _name_set(entries: Any, *, filename: str) -> Set[str]:
    if _is_map(entries): return {canonical_name((value.get("name") if _is_map(value) else None) or key) for key, value in entries.items()}
    if not _is_seq(entries): raise DataContractError(f"{filename} 结构非法：期望数组或对象")
    names = {canonical_name(e.get("name")) for e in entries if _is_map(e) and e.get("name")} | {canonical_name(e) for e in entries if isinstance(e, str)}
    if not names: raise DataContractError(f"{filename} 未解析出任何实体名")
    return names
def _sorted_sample(values: Iterable[str], limit: int = 12) -> str:
    items = sorted(str(v) for v in values)
    return ", ".join(items[:limit]) + f" ... (+{len(items) - limit})" if len(items) > limit else ", ".join(items)
def _diff_message(kind: str, missing: Iterable[str], extra: Iterable[str]) -> Optional[str]:
    missing_list, extra_list = sorted(missing), sorted(extra)
    if not missing_list and not extra_list: return None
    parts = [f"{kind} 不一致"] + ([f"缺失 {len(missing_list)}: {_sorted_sample(missing_list)}"] if missing_list else []) + ([f"多出 {len(extra_list)}: {_sorted_sample(extra_list)}"] if extra_list else [])
    return "；".join(parts)
def _check_count(result: CheckResult, label: str, actual: int, expected: int) -> None:
    result.stats[label] = actual
    if actual != expected: result.errors.append(f"{label} 数量契约不符：期望 {expected}，实际 {actual}")
def _collect_strings(container: Any, field_name: str) -> Set[str]:
    raw = container.get(field_name) if _is_map(container) else None
    if isinstance(raw, str): return {raw}
    return {item for item in raw if isinstance(item, str) and item.strip()} if _is_seq(raw) else set()
def check_characters_and_roles(data_dir: Path) -> CheckResult:
    result = CheckResult(name="check_characters_and_roles")
    docs = _load(result, data_dir, "characters.json", "role_classifications.json", "bwiki_characters_s2.json")
    if docs is None: return result
    characters, role_doc, bwiki = docs
    if (bad := _fail_if(result, ((characters, _is_seq, "characters.json 顶层必须是数组"), (role_doc, _is_map, "role_classifications.json 顶层必须是对象"), (bwiki, _is_seq, "bwiki_characters_s2.json 顶层必须是数组")))): return bad
    char_names: List[str] = []
    for entry in characters:
        if not _is_map(entry): result.errors.append("characters.json 存在非对象条目"); continue
        name = canonical_name(entry.get("name"))
        if not name: result.errors.append("characters.json 存在缺 name 的条目"); continue
        char_names.append(name)
        [result.errors.append(m) for ok, m in ((not isinstance(entry.get("cost"), (int, float)) or isinstance(entry.get("cost"), bool), f"角色 '{name}' 缺少合法数值 cost"), (not str(entry.get("position") or "").strip(), f"角色 '{name}' 缺少 position")) if ok]
    if (dup_char := {n for n in char_names if char_names.count(n) > 1}): result.errors.append(f"characters.json 存在重复角色名: {_sorted_sample(dup_char)}")
    roles = role_doc.get("roles")
    if not _is_map(roles): return result.fail("role_classifications.json 缺少 roles 对象")
    role_names, char_set = {canonical_name(k) for k in roles}, set(char_names)
    result.errors.extend(filter(None, [_diff_message("characters.json ↔ role_classifications.json", char_set - role_names, role_names - char_set)]))
    if len(roles) != len(char_names): result.errors.append(f"角色数与分类数不相等：characters.json {len(char_names)} vs role_classifications.json {len(roles)}")
    valid_types = role_doc.get("valid_types")
    valid_type_set = {str(x).strip() for x in valid_types if str(x).strip()} if _is_seq(valid_types) else set()
    for name, types in roles.items():
        if not _is_seq(types) or not types: result.errors.append(f"角色分类 '{canonical_name(name)}' 必须是非空类型数组"); continue
        [result.errors.append(f"角色分类 '{canonical_name(name)}' 使用未登记定位 '{str(t).strip()}'（合法值: {_sorted_sample(valid_type_set)}）") for t in types if valid_type_set and str(t).strip() not in valid_type_set]
    bwiki_names = {canonical_name(entry.get("name")) for entry in bwiki if _is_map(entry)}
    bwiki_names.discard("")
    mapped = {KNOWN_BWIKI_CHARACTER_ALIASES.get(n, n) for n in char_names}
    result.errors.extend(filter(None, [_diff_message("characters.json ↔ bwiki_characters_s2.json（含已登记别名）", mapped - bwiki_names, bwiki_names - mapped)]))
    if len(bwiki) != len(char_names): result.errors.append(f"bwiki 图鉴角色数不符：characters.json {len(char_names)} vs bwiki_characters_s2.json {len(bwiki)}")
    [result.errors.append(m) for k, w in KNOWN_BWIKI_CHARACTER_ALIASES.items() for ok, m in ((k not in char_set, f"已登记别名映射的本地角色 '{k}' 不在 characters.json"), (canonical_name(w) not in bwiki_names, f"已登记别名映射的图鉴名 '{w}' 不在 bwiki_characters_s2.json")) if ok]
    result.stats.update({"characters": len(char_names), "role_classifications": len(roles), "bwiki_characters": len(bwiki), "known_aliases": len(KNOWN_BWIKI_CHARACTER_ALIASES)}); return result
def check_bonds(data_dir: Path) -> CheckResult:
    result = CheckResult(name="check_bonds")
    docs = _load(result, data_dir, "bonds.json", "bond_tiers.json", "bond_classifications.json", "characters.json")
    if docs is None: return result
    bonds, tier_doc, class_doc, characters = docs
    if (bad := _fail_if(result, ((bonds, _is_seq, "bonds.json 顶层必须是数组"), (tier_doc, _is_map, "bond_tiers.json 顶层必须是对象"), (class_doc, _is_map, "bond_classifications.json 顶层必须是对象")))): return bad
    bond_ids: Dict[str, str] = {}; bond_names: Set[str] = set(); breakpoints_by_id: Dict[str, List[int]] = {}; _check_count(result, "bonds", len(bonds), EXPECTED_BOND_COUNT)
    char_names = {canonical_name(c.get("name")) for c in characters if _is_map(c)}
    for entry in bonds:
        if not _is_map(entry): result.errors.append("bonds.json 存在非对象条目"); continue
        name, bid = canonical_name(entry.get("name")), str(entry.get("id") or "").strip()
        if not name or not bid: result.errors.append(f"bonds.json 存在缺 id/name 的条目: {entry!r}"); continue
        if bid in bond_ids: result.errors.append(f"bonds.json 羁绊 id 重复: {bid}")
        bond_ids[bid] = name; bond_names.add(name)
        values: List[int] = []
        if _is_seq(raw_bp := entry.get("breakpoints")) and raw_bp:
            for item in raw_bp:
                if not isinstance(item, int) or isinstance(item, bool): result.errors.append(f"羁绊 '{name}'({bid}) 的 breakpoints 含非整数项: {item!r}"); break
                values.append(item)
            breakpoints_by_id[bid] = values
        else: result.errors.append(f"羁绊 '{name}'({bid}) 缺少合法 breakpoints")
        for member in entry.get("characters") or []:
            if (m := canonical_name(member.get("name")) if _is_map(member) else "") and m not in char_names: result.errors.append(f"羁绊 '{name}' 成员 '{m}' 不在 characters.json")
    tiers = tier_doc.get("tiers")
    if not _is_map(tiers): return result.fail("bond_tiers.json 缺少 tiers 对象")
    tier_ids = {str(k).strip() for k in tiers}
    result.errors.extend(filter(None, [_diff_message("bonds.json ↔ bond_tiers.json", set(bond_ids) - tier_ids, tier_ids - set(bond_ids))]))
    for bid, values in breakpoints_by_id.items():
        if _is_seq(ts := tiers.get(bid)) and list(ts) != values: result.errors.append(f"羁绊 {bid} 档位不一致：bonds.json breakpoints={values} vs bond_tiers.json={list(ts)}")
    bond_classes = class_doc.get("bonds")
    if not _is_map(bond_classes): return result.fail("bond_classifications.json 缺少 bonds 对象")
    class_names = {canonical_name(k) for k in bond_classes}
    result.errors.extend(filter(None, [_diff_message("bonds.json ↔ bond_classifications.json", bond_names - class_names, class_names - bond_names)]))
    result.stats.update({"bonds": len(bonds), "bond_tiers": len(tiers), "bond_classifications": len(bond_classes), "single_bonds": len([1 for e in bonds if _is_map(e) and "单人" in str(e.get("type") or "")])}); return result
def _synthesis_tree_names(tree_doc: Mapping) -> Set[str]:
    names: Set[str] = set()
    for key in ("base_items", "advanced_items", "emblems", "diamonds", "special_recipes"):
        section = tree_doc.get(key)
        if _is_map(section): names |= {canonical_name(v.get("name") if _is_map(v) else k) or canonical_name(k) for k, v in section.items()}
        elif _is_seq(section): names |= {canonical_name(i.get("name")) if _is_map(i) else canonical_name(i) for i in section if _is_map(i) or isinstance(i, str)}
    names.discard("")
    return names
def check_aliases(data_dir: Path) -> CheckResult:
    result = CheckResult(name="check_aliases")
    docs = _load(result, data_dir, "character_alias.json", "characters.json", "bonds.json", "equipment_synthesis_tree.json", "partner_variants.json", "equipment.json")
    if docs is None: return result
    aliases, characters, bonds, tree_doc, partner_doc, equipment = docs
    if (bad := _fail_if(result, ((aliases, _is_map, "character_alias.json 顶层必须是 {别名: 标准名} 扁平对象"), (tree_doc, _is_map, "equipment_synthesis_tree.json 顶层必须是对象"), (partner_doc, _is_map, "partner_variants.json 顶层必须是对象")))): return bad
    characters_domain, bonds_domain = _name_set(characters, filename="characters.json"), _name_set(bonds, filename="bonds.json")
    equipment_domain, tree_domain = _name_set(equipment, filename="equipment.json"), _synthesis_tree_names(tree_doc)
    partner_domain = {canonical_name(v.get("partner_name")) for v in variants.values() if _is_map(v)} if _is_map(variants := partner_doc.get("by_variant_id")) else set()
    partner_domain.discard("")
    special_units_domain: Set[str] = set()
    try:
        import yaml as _yaml
        sr_path = data_dir / "season_rules.yaml"
        if sr_path.is_file():
            sr_doc = _yaml.safe_load(sr_path.read_text(encoding="utf-8")) or {}
            if _is_map(sr_doc) and _is_map(sr_doc.get("role_traits")):
                special_units_domain = {
                    canonical_name(k)
                    for k, v in sr_doc["role_traits"].items()
                    if _is_map(v) and v.get("is_special_entity") and canonical_name(k)
                }
    except Exception:
        pass
    domain = characters_domain | bonds_domain | tree_domain | partner_domain | equipment_domain | special_units_domain
    dangling: List[str] = []; equipment_targets = empty_slot_targets = 0
    for raw_key, raw_target in aliases.items():
        key, target = str(raw_key or "").strip(), canonical_name(raw_target)
        if not key: result.errors.append("character_alias.json 存在空别名键"); continue
        if not target: result.errors.append(f"别名 '{key}' 的目标为空"); continue
        if key.lower().startswith("empty") and target in {"空", "empty"}: empty_slot_targets += 1; continue
        if target not in domain: dangling.append(f"{key} -> {target}")
        elif target in equipment_domain or target in tree_domain: equipment_targets += 1
    if dangling: result.errors.append(f"character_alias.json 存在 {len(dangling)} 条悬空目标: {_sorted_sample(dangling)}")
    result.stats.update({"aliases": len(aliases), "dangling_targets": len(dangling), "equipment_targets": equipment_targets, "empty_slot_targets": empty_slot_targets, "domain_size": len(domain)}); return result
def check_equipment(data_dir: Path) -> CheckResult:
    result = CheckResult(name="check_equipment")
    docs = _load(result, data_dir, "equipment_synthesis_tree.json", "equipment_codex_official.json", "equipment.json", "equipment_weights.json")
    if docs is None: return result
    tree_doc, codex_doc, equipment, weights = docs
    if (bad := _fail_if(result, ((tree_doc, _is_map, "equipment_synthesis_tree.json 顶层必须是对象"), (codex_doc, _is_map, "equipment_codex_official.json 顶层必须是对象"), (weights, _is_map, "equipment_weights.json 顶层必须是 {装备名: 权重} 对象")))): return bad
    base_items, advanced_items, emblems = tree_doc.get("base_items"), tree_doc.get("advanced_items"), tree_doc.get("emblems")
    if (bad := _fail_if(result, ((base_items, _is_map, "equipment_synthesis_tree.base_items 必须是对象"), (advanced_items, _is_map, "equipment_synthesis_tree.advanced_items 必须是对象"), (emblems, _is_map, "equipment_synthesis_tree.emblems 必须是对象")))): return bad
    [_check_count(result, k, len(v), e) for k, v, e in (("base_items", base_items, EXPECTED_BASE_ITEM_COUNT), ("advanced_items", advanced_items, EXPECTED_ADVANCED_ITEM_COUNT), ("emblems", emblems, EXPECTED_EMBLEM_COUNT))]
    base_names, advanced_names, emblem_names = (_name_set(v, filename=f) for v, f in ((base_items, "equipment_synthesis_tree.base_items"), (advanced_items, "equipment_synthesis_tree.advanced_items"), (emblems, "equipment_synthesis_tree.emblems")))
    tree_names = _synthesis_tree_names(tree_doc)
    component_count = 0
    for recipe_name, recipe in advanced_items.items():
        if not _is_map(recipe): result.errors.append(f"进阶装备 '{recipe_name}' 定义必须是对象"); continue
        components = recipe.get("components")
        if not _is_seq(components) or not components: result.errors.append(f"进阶装备 '{recipe_name}' 缺少 components 组件数组"); continue
        component_count += len(components)
        [result.errors.append(f"进阶装备 '{recipe_name}' 的组件 '{canonical_name(c)}' 不在 8 件基础装备内") for c in components if canonical_name(c) not in base_names]
    codex_items = codex_doc.get("items")
    if not _is_map(codex_items): return result.fail("equipment_codex_official.json 缺少 items 对象")
    codex_names = {canonical_name(k) for k in codex_items}
    equipment_names = _name_set(equipment, filename="equipment.json")
    result.errors.extend(filter(None, [_diff_message("synthesis_tree ⊂ codex", tree_names - codex_names, set())]))
    result.errors.extend(filter(None, [_diff_message("codex ⊂ equipment.json", codex_names - equipment_names, set())]))
    if isinstance(total := codex_doc.get("total_count"), int) and total != len(codex_items): result.errors.append(f"equipment_codex_official.total_count 与 items 实际条数不符：{total} vs {len(codex_items)}")
    weight_names = {canonical_name(k) for k in weights}
    required = base_names | advanced_names | emblem_names
    missing, extras = required - weight_names, weight_names - required
    if missing: result.errors.append(f"equipment_weights.json 缺少 {len(missing)}/{len(required)} 条权重: {_sorted_sample(missing)}")
    if extras: result.errors.append(f"equipment_weights.json 含 {len(extras)} 条不属于 8+36+21 契约域的条目: {_sorted_sample(extras)}")
    _check_count(result, "equipment_weights", len(weights), EXPECTED_EQUIPMENT_WEIGHT_COUNT)
    [result.errors.append(f"装备权重 '{name}' 不是数值: {value!r}") for name, value in weights.items() if isinstance(value, bool) or not isinstance(value, (int, float))]
    result.stats.update({"synthesis_tree_names": len(tree_names), "codex_items": len(codex_items), "equipment": len(equipment_names), "advanced_components": component_count, "equipment_weights_missing": len(missing)}); return result
def check_partners(data_dir: Path) -> CheckResult:
    result = CheckResult(name="check_partners")
    docs = _load(result, data_dir, "partner_variants.json", "partner_rules.yaml")
    if docs is None: return result
    variant_doc, rules_doc = docs
    if (bad := _fail_if(result, ((variant_doc, _is_map, "partner_variants.json 顶层必须是对象"), (rules_doc, _is_map, "partner_rules.yaml 顶层必须是对象")))): return bad
    variants, rules = variant_doc.get("by_variant_id"), rules_doc.get("rules")
    if (bad := _fail_if(result, ((variants, _is_map, "partner_variants.json 缺少 by_variant_id 对象"), (rules, _is_seq, "partner_rules.yaml 缺少 rules 数组")))): return bad
    variant_partners: Dict[str, int] = {}
    for vid, entry in variants.items():
        if not _is_map(entry): result.errors.append(f"伙伴变体 '{vid}' 定义必须是对象"); continue
        name = canonical_name(entry.get("partner_name"))
        if not name: result.errors.append(f"伙伴变体 '{vid}' 缺少 partner_name"); continue
        variant_partners[name] = variant_partners.get(name, 0) + 1
    rule_partners: Set[str] = set(); rule_variant_ids: Set[str] = set(); rule_ids: Set[str] = set()
    for idx, rule in enumerate(rules, start=1):
        if not _is_map(rule): result.errors.append(f"partner_rules.yaml 第 {idx} 条规则不是对象"); continue
        name = canonical_name(rule.get("partner_name"))
        if not name: result.errors.append(f"partner_rules.yaml 第 {idx} 条规则缺少 partner_name"); continue
        rule_partners.add(name)
        rid, vid = str(rule.get("rule_id") or "").strip(), str(rule.get("variant_id") or "").strip()
        if rid: [result.errors.append(f"partner_rules.yaml rule_id 重复: {rid}") for _ in (0,) if rid in rule_ids]; rule_ids.add(rid)
        if not vid: result.errors.append(f"伙伴规则 '{rid or idx}' 缺少 variant_id")
        elif vid not in variants: result.errors.append(f"伙伴规则 '{rid or idx}' 的 variant_id '{vid}' 不在 partner_variants.json")
        else: rule_variant_ids.add(vid)
    result.errors.extend(filter(None, [_diff_message("partner_variants.json ⊆ partner_rules.yaml", set(variant_partners) - rule_partners, set())])); _check_count(result, "partners", len(variant_partners), EXPECTED_PARTNER_COUNT)
    if (orphan_rules := rule_partners - set(variant_partners)): result.errors.append(f"partner_rules.yaml 含 partner_variants.json 中不存在的伙伴: {_sorted_sample(orphan_rules)}")
    result.stats.update({"variant_partners": len(variant_partners), "rule_partners": len(rule_partners), "rules": len(rules), "covered_variants": len(rule_variant_ids), "partner_variants": len(variants)}); return result
def check_halos_bosses_lineups(data_dir: Path) -> CheckResult:
    result = CheckResult(name="check_halos_bosses_lineups")
    docs = _load(result, data_dir, "protagonist_halo_rules.yaml", "protagonist_halo_weights.json", "boss_counters.json", "bwiki_bosses.json", "ml/official_curated_lineups.jsonl", "high_impact_investment_rules.yaml", "sr_wiki_investment_environments.json", "sr_wiki_investment_strategies.json", "characters.json", "bonds.json", "equipment.json")
    if docs is None: return result
    halo_rules_doc, halo_weights_doc, boss_doc, bwiki_bosses, lineups, high_impact, envs, strategies, characters, bonds, equipment = docs
    if (bad := _fail_if(result, ((halo_rules_doc, _is_map, "protagonist_halo_rules.yaml 顶层必须是对象"), (halo_weights_doc, _is_map, "protagonist_halo_weights.json 顶层必须是对象")))): return bad
    halo_rules, halo_weights = halo_rules_doc.get("rules"), halo_weights_doc.get("by_title")
    if (bad := _fail_if(result, ((halo_rules, _is_seq, "protagonist_halo_rules.yaml 缺少 rules 数组"), (halo_weights, _is_map, "protagonist_halo_weights.json 缺少 by_title 对象")))): return bad
    rule_titles: Set[str] = set()
    for idx, rule in enumerate(halo_rules, start=1):
        if not _is_map(rule): result.errors.append(f"光环规则第 {idx} 条不是对象"); continue
        title = canonical_name(rule.get("title"))
        if not title: result.errors.append(f"光环规则第 {idx} 条缺少 title"); continue
        if title in rule_titles: result.errors.append(f"光环规则 title 重复: {title}")
        rule_titles.add(title)
    weight_titles = {canonical_name(k) for k in halo_weights}
    result.errors.extend(filter(None, [_diff_message("光环规则 ↔ 光环权重", rule_titles - weight_titles, weight_titles - rule_titles)])); [_check_count(result, k, len(v), EXPECTED_HALO_RULE_COUNT) for k, v in (("halo_rules", halo_rules), ("halo_weights", halo_weights))]
    if isinstance(total := halo_weights_doc.get("total_count"), int) and total != len(halo_weights): result.errors.append(f"protagonist_halo_weights.total_count 与实际权重数不符：{total} vs {len(halo_weights)}")
    if (bad := _fail_if(result, ((boss_doc, _is_map, "boss_counters.json 顶层必须是对象"), (bwiki_bosses, _is_map, "bwiki_bosses.json 顶层必须是对象")))): return bad
    if not _is_map(counter_bosses := boss_doc.get("bosses")): return result.fail("boss_counters.json 缺少 bosses 对象")
    _check_count(result, "bosses", len(counter_bosses), EXPECTED_BOSS_COUNT)
    if not _is_seq(competitors := bwiki_bosses.get("competitors")): return result.fail("bwiki_bosses.json 缺少 competitors 数组")
    wiki_names = {canonical_name(b.get("name")) for g in competitors if _is_map(g) for b in (g.get("bosses") or []) if _is_map(b)} - {""}
    counter_names = {canonical_name(k) for k in counter_bosses} - {""}
    if len(counter_names) != len(counter_bosses): result.errors.append("boss_counters.json 归一化后存在重复 Boss 名")
    result.errors.extend(filter(None, [_diff_message("boss_counters.json ↔ bwiki_bosses.json", counter_names - wiki_names, wiki_names - counter_names)]))
    _check_count(result, "bwiki_bosses", len(wiki_names), EXPECTED_BOSS_COUNT)
    if isinstance(declared := bwiki_bosses.get("total_groups"), int) and declared != EXPECTED_BOSS_COUNT: result.errors.append(f"bwiki_bosses.total_groups 契约不符：期望 {EXPECTED_BOSS_COUNT}，实际 {declared}")
    characters_domain = {canonical_name(c.get("name")) for c in characters if _is_map(c)}; bonds_domain = {canonical_name(b.get("name")) for b in bonds if _is_map(b)}
    for boss_name, entry in counter_bosses.items():
        if not _is_map(entry): continue
        [result.errors.append(f"Boss '{canonical_name(boss_name)}' 的 counter_bonds 引用未知羁绊 '{canonical_name(b)}'") for b in (entry.get("counter_bonds") or []) if canonical_name(b) and canonical_name(b) not in bonds_domain]
        [result.errors.append(f"Boss '{canonical_name(boss_name)}' 的 counter_roles 引用未知角色 '{canonical_name(r)}'") for r in (entry.get("counter_roles") or []) if canonical_name(r) and canonical_name(r) not in characters_domain]
    if not _is_seq(lineups): return result.fail("official_curated_lineups.jsonl 解析结果非法")
    _check_count(result, "lineups", len(lineups), EXPECTED_LINEUP_COUNT)
    equipment_names = {canonical_name(e.get("name")) for e in equipment if _is_map(e)}; strategies_domain = {canonical_name(s.get("title")) for s in strategies if _is_map(s) and s.get("title")}; environments_domain = {canonical_name(e.get("title")) for e in envs if _is_map(e) and e.get("title")}
    unknown: List[str] = []
    field_groups = ((("roles", "main_carries"), characters_domain), (("main_bond", "support_bond"), bonds_domain), (("core_equipments", "basic_equip_priority", "advanced_equip_priority"), equipment_names), (("protagonist_halos",), weight_titles), (("preferred_strategies", "secondary_strategies"), strategies_domain), (("recommended_environments",), environments_domain))
    for idx, lineup in enumerate(lineups, start=1):
        if not _is_map(lineup): result.errors.append(f"official_curated_lineups.jsonl 第 {idx} 行不是对象"); continue
        label = str(lineup.get("post_id") or f"line {idx}")
        [unknown.append(f"{label}.{fn}={canonical_name(n)}") for fns, domain in field_groups for fn in fns for n in _collect_strings(lineup, fn) if canonical_name(n) not in domain]
        role_equipments = lineup.get("role_equipments") if _is_map(lineup.get("role_equipments")) else {}
        [unknown.append(f"{label}.role_equipments={canonical_name(rn)}") for rn in role_equipments if canonical_name(rn) not in characters_domain]
        [unknown.append(f"{label}.role_equipments.{k}={canonical_name(i)}") for payload in role_equipments.values() for k in ("preferred", "secondary") for i in ((payload.get(k) or []) if _is_map(payload) else []) if isinstance(i, str) and i.strip() and canonical_name(i) not in equipment_names]
        opening = lineup.get("opening_conditions") if _is_map(lineup.get("opening_conditions")) else {}
        [unknown.append(f"{label}.opening_conditions.{k}={canonical_name(i)}") for k, domain in (("required_opening_roles", characters_domain), ("recommended_opening_roles", characters_domain), ("favorable_environments", environments_domain), ("favorable_strategies", strategies_domain)) for i in (opening.get(k) or []) if isinstance(i, str) and i.strip() and canonical_name(i) not in domain]
    if unknown: result.errors.append(f"official_curated_lineups.jsonl 存在 {len(unknown)} 处未知引用: {_sorted_sample(unknown)}")
    if not _is_map(high_impact): return result.fail("high_impact_investment_rules.yaml 顶层必须是对象")
    if not _is_seq(investment_rules := high_impact.get("rules")): return result.fail("high_impact_investment_rules.yaml 缺少 rules 数组")
    environment_ids = {e.get("content_id") for e in envs if _is_map(e) and e.get("content_id") is not None}; strategy_ids = {s.get("content_id") for s in strategies if _is_map(s) and s.get("content_id") is not None}
    dangling_rules: List[str] = []
    for rule in investment_rules:
        if not _is_map(rule): result.errors.append("high_impact_investment_rules.yaml 存在非对象规则"); continue
        rid, content_id, source_type = str(rule.get("rule_id") or "").strip() or "<no rule_id>", rule.get("content_id"), str(rule.get("source_type") or "").strip().lower()
        if source_type == "environment": [dangling_rules.append(f"{rid}(env:{content_id})") for _ in (0,) if content_id not in environment_ids]
        elif source_type == "strategy": [dangling_rules.append(f"{rid}(strategy:{content_id})") for _ in (0,) if content_id not in strategy_ids]
        else: result.errors.append(f"投资规则 '{rid}' 的 source_type 非法: {source_type!r}")
    if dangling_rules: result.errors.append(f"high_impact_investment_rules.yaml 存在 {len(dangling_rules)} 条悬空 content_id: {_sorted_sample(dangling_rules)}")
    result.stats.update({"halo_rules": len(halo_rules), "halo_weights": len(halo_weights), "bosses": len(counter_bosses), "bwiki_bosses": len(wiki_names), "lineups": len(lineups), "lineup_unknown_refs": len(unknown), "investment_rules": len(investment_rules), "investment_dangling": len(dangling_rules)}); return result
ALL_CHECKS = (check_characters_and_roles, check_bonds, check_aliases, check_equipment, check_partners, check_halos_bosses_lineups)
def run_all_checks(data_dir: Optional[Path] = None) -> VerificationReport:
    root = (Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR).resolve()
    report = VerificationReport(data_dir=str(root))
    for checker in ALL_CHECKS:
        try: report.checks.append(checker(root))
        except Exception as exc: failed = CheckResult(name=checker.__name__); failed.errors.append(f"检查执行异常: {type(exc).__name__}: {exc}"); report.checks.append(failed)
    return report
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Season 2 数据一致性契约门禁：交叉校验 data/ 下的 SSOT / 分类库 / 权重 / 攻略产出。")
    parser.add_argument("--data-dir", default=None, help=f"数据目录（默认 {DEFAULT_DATA_DIR}）")
    parser.add_argument("--strict", action="store_true", help="严格模式：任何警告也视为失败（推荐 CI 使用）")
    parser.add_argument("--json", action="store_true", help="以 JSON 打印完整报告")
    parser.add_argument("--quiet", action="store_true", help="仅在失败时打印")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_all_checks(args.data_dir); ok = report.strict_ok if args.strict else report.ok
    if args.json: print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    elif not args.quiet or not ok: print(report.format_text(strict=args.strict))
    if ok: return 0
    [print(f"ERROR {message}", file=sys.stderr) for message in report.errors]
    [print(f"WARNING {message}", file=sys.stderr) for message in report.warnings] if args.strict else None
    return 1
if __name__ == "__main__":
    raise SystemExit(main())
