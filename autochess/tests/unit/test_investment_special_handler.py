# -*- coding: utf-8 -*-
"""
tests/unit/test_investment_special_handler.py - 高影响投资环境与投资策略专项处理单元测试

验证清单：
1. 100% 零编造回溯校验：data/high_impact_investment_rules.yaml 每条规则的 content_id、title、
   official_description 均严格存在于官方百科 JSON 中，且羁绊/角色/覆写键全部合法；
2. 严苛 Layer ②/③ 分离自检：core/decision/investment_special_handler.py 源码与 AST 字符串字面量
   零硬编码任何官方中文环境/策略标题；
3. 标识符匹配（title / 规范化去空白标题 / content_id / rule_id）与同名多 ID 去重；
4. 七大机制类别核心场景与多规则冲突安全归并（买断制 vs 利息上调、控制规模钳制等级上限、
   低血量保命守卫、卖血买经验安全血线、备战席/装备冲突告警等）；
5. SpecialOverrideRegistry 钩子集成、DataRepository 热重载与单例行为。
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import time

import pytest
import yaml

from core.decision.investment_special_handler import (
    InvestmentImpactAssessment,
    InvestmentImpactRule,
    InvestmentSpecialHandler,
    get_investment_special_handler,
    normalize_investment_key,
    reset_investment_special_handler,
)
from core.decision.special_overrides import (
    ResolvedSpecialOverrides,
    SpecialOverrideContext,
    SpecialOverrideRegistry,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RULES_YAML_PATH = DATA_DIR / "high_impact_investment_rules.yaml"
HANDLER_PY_PATH = PROJECT_ROOT / "core" / "decision" / "investment_special_handler.py"


@pytest.fixture(scope="module")
def official_data():
    envs = json.loads((DATA_DIR / "sr_wiki_investment_environments.json").read_text(encoding="utf-8"))
    strats = json.loads((DATA_DIR / "sr_wiki_investment_strategies.json").read_text(encoding="utf-8"))
    bonds = json.loads((DATA_DIR / "bonds.json").read_text(encoding="utf-8"))
    chars = json.loads((DATA_DIR / "characters.json").read_text(encoding="utf-8"))
    return {
        "envs": envs,
        "strats": strats,
        "env_by_cid": {int(x["content_id"]): x for x in envs},
        "strat_by_cid": {int(x["content_id"]): x for x in strats},
        "valid_bonds": {b["name"] for b in bonds},
        "valid_chars": {c["name"] for c in chars},
    }


@pytest.fixture
def handler() -> InvestmentSpecialHandler:
    return InvestmentSpecialHandler(data_dir=DATA_DIR)


# =============================================================================
# 1. 官方数据源 100% 零编造回溯校验
# =============================================================================


def test_rules_yaml_strict_official_traceability(official_data):
    """每一条规则的 content_id / title / official_description 必须 100% 源自官方 JSON"""
    assert RULES_YAML_PATH.is_file(), "缺少 data/high_impact_investment_rules.yaml"
    doc = yaml.safe_load(RULES_YAML_PATH.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    rules = doc.get("rules")
    assert isinstance(rules, list) and len(rules) >= 200

    from dataclasses import fields as dc_fields

    allowed_override_keys = {
        f.name for f in dc_fields(ResolvedSpecialOverrides) if f.name != "matched_rule_ids"
    }
    assert len(allowed_override_keys) >= 13

    seen_rule_ids = set()
    seen_source_cid = set()
    env_count = 0
    strat_count = 0

    for item in rules:
        rid = item["rule_id"]
        assert rid and rid not in seen_rule_ids, f"重复或空的 rule_id: {rid}"
        seen_rule_ids.add(rid)

        stype = item["source_type"]
        assert stype in ("environment", "strategy"), f"非法 source_type: {stype}"
        cid = int(item["content_id"])
        assert (stype, cid) not in seen_source_cid, f"重复条目: {(stype, cid)}"
        seen_source_cid.add((stype, cid))

        if stype == "environment":
            env_count += 1
            src_map = official_data["env_by_cid"]
        else:
            strat_count += 1
            src_map = official_data["strat_by_cid"]

        assert cid in src_map, f"编造或不存在的官方 {stype} content_id={cid} ({item.get('title')})"
        official = src_map[cid]
        assert item["title"] == official["title"], (
            f"标题与官方 JSON 不一致: {item['title']!r} != {official['title']!r}"
        )
        official_desc = (official.get("basic_info") or {}).get("介绍", "")
        assert item["official_description"] == official_desc, (
            f"官方描述与 JSON 不一致 ({rid}): {item['official_description']!r} != {official_desc!r}"
        )

        # 校验 override_patch 字段名、羁绊名与角色名全部合法
        ov = item.get("override_patch") or {}
        assert set(ov.keys()).issubset(allowed_override_keys), f"非法 override_patch 键: {rid}"

        for bond_name in (item.get("bond_biases") or {}).keys():
            assert bond_name in official_data["valid_bonds"], f"非法羁绊名 {bond_name} in {rid}"

        for role_name in ov.get("preferred_roles") or ():
            assert role_name in official_data["valid_chars"], f"非法 preferred_role {role_name} in {rid}"
        for role_name in ov.get("forbidden_roles") or ():
            assert role_name in official_data["valid_chars"], f"非法 forbidden_role {role_name} in {rid}"
        for role_name in (ov.get("role_score_bonuses") or {}).keys():
            assert role_name in official_data["valid_chars"], f"非法 role_score_bonus {role_name} in {rid}"
        for role_name in (ov.get("role_score_multipliers") or {}).keys():
            assert role_name in official_data["valid_chars"], f"非法 role_score_mult {role_name} in {rid}"

    assert env_count >= 55
    assert strat_count >= 170


# =============================================================================
# 2. Layer ②/③ 分离：handler 源码零硬编码具体中文环境/策略标题
# =============================================================================


def test_handler_source_has_zero_hardcoded_official_titles(official_data):
    """AST 字符串字面量与全文自检：investment_special_handler.py 严禁硬编码任何官方中文条目名"""
    source = HANDLER_PY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(HANDLER_PY_PATH))

    string_literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]

    all_official_titles = {
        str(x["title"]).strip()
        for x in (official_data["envs"] + official_data["strats"])
        if str(x.get("title") or "").strip()
    }

    # 1) AST 中不允许出现任何与官方环境/策略标题相等或包含官方标题（长度>=3）的字符串字面量
    for lit in string_literals:
        clean_lit = lit.strip()
        assert clean_lit not in all_official_titles, f"源码字符串字面量硬编码了官方标题: {clean_lit!r}"
        for title in all_official_titles:
            if len(title) >= 3 and title in clean_lit:
                pytest.fail(f"源码字符串字面量 {clean_lit!r} 包含了官方标题 {title!r}")

    # 2) 全文注释与代码中也不允许出现任意 3 字及以上官方标题
    for title in all_official_titles:
        if len(title) >= 3:
            assert title not in source, f"handler 源码中出现了硬编码官方标题: {title!r}"


# =============================================================================
# 3. 匹配能力与别名去重
# =============================================================================


def test_matching_by_title_normalized_content_id_and_dedup(handler: InvestmentSpecialHandler):
    # 按官方标题、规范化去空白/标点标题、content_id（int/str）、rule_id 匹配
    r1 = handler.match_rule("买断制", source_type="strategy")
    r2 = handler.match_rule("  买 断 制 ", source_type="strategy")
    r3 = handler.match_rule(8458, source_type="strategy")
    r4 = handler.match_rule("8458", source_type="strategy")
    assert r1 is not None and r1 == r2 == r3 == r4
    assert isinstance(r1, InvestmentImpactRule)
    assert r1.content_id == 8458

    # 带中点/叹号的规范化匹配
    assert handler.match_rule("采购专员彩", source_type="strategy").content_id == 8482
    assert handler.match_rule("双手狸开键盘", source_type="strategy").content_id == 8439
    assert handler.match_rule("银金彩", source_type="environment").content_id == 8575
    assert normalize_investment_key("  银·金·彩！ ") == "银金彩"

    # 同名双 ID（群攻概念股: 8612 vs 8587）精确区分与去重
    a_alt = handler.assess(environments=("8587", "群攻概念股"))
    assert len(a_alt.matched_rules) == 1
    assert a_alt.matched_rules[0].content_id == 8587

    # 同一规则同时传入 title 与 content_id 时不得重复叠加
    a_dedup = handler.assess(strategies=("利息上调", "8457"))
    assert len(a_dedup.matched_rules) == 1
    assert a_dedup.override_patch.interest_cap_override == 100


# =============================================================================
# 4. 七大机制类别核心场景校验
# =============================================================================


def test_bond_and_roster_bias_scenarios(handler: InvestmentSpecialHandler):
    # 概念股 + 星徽套组叠加
    res = handler.assess(
        environments=("反击概念股",),
        strategies=("反击星徽套组",),
    )
    assert isinstance(res, InvestmentImpactAssessment)
    assert res.bond_biases["反击"] == pytest.approx(85.0)
    assert res.override_patch.role_score_bonuses["云璃"] == pytest.approx(25.0)
    assert "bond_and_roster_bias" in res.active_categories
    assert len(res.advisories) == 2

    # 多元化团队（4 人口羁绊硬上限）+ 独狼（零非独立羁绊）
    div = handler.assess(strategies=("多元化团队",))
    assert div.behavior_flags["bond_cap_units"] == 4
    assert div.cost_tier_bonuses[5] > 0

    wolf = handler.assess(strategies=("独狼",))
    assert wolf.behavior_flags["zero_synergy_solo_carry"] is True

    # 8 羁绊任务达成检测
    quest = handler.assess(
        strategies=("不要小看我们的羁绊",),
        active_synergies=("能量", "反击", "欢愉", "召唤", "击破", "连击", "群攻", "追击"),
    )
    assert quest.behavior_flags["synergy_quest_ready"] is True


def test_economy_and_interest_and_conflict_safe_merging(handler: InvestmentSpecialHandler):
    # 买断制 + 利息上调：硬禁息优先于利息上调，利息上限必须保持为 0
    conflict = handler.assess(strategies=("利息上调", "买断制"))
    assert conflict.override_patch.interest_cap_override == 0
    assert conflict.override_patch.gold_floor_override == 0
    assert conflict.behavior_flags["no_interest"] is True

    # 买断制 + 本金充裕：无利息但保留 80 金免费刷新非利息囤金目标
    mix = handler.assess(strategies=("买断制", "本金充裕"))
    assert mix.override_patch.interest_cap_override == 0
    assert mix.override_patch.gold_floor_override == 80

    # 开源节流 + 利息上调：利息上限取较大明确值 100，保留零消费标志
    both_cap = handler.assess(strategies=("开源节流", "利息上调"))
    assert both_cap.override_patch.interest_cap_override == 100
    assert both_cap.override_patch.gold_floor_override == 100
    assert both_cap.behavior_flags["zero_spend_turn_reward"] == "max_interest_9g"

    # 决议：娱乐星球 高血量憋 180 金 vs 低血量自动触发保命放宽底线
    safe_planet = handler.assess(strategies=("决议：娱乐星球",), gold=120, hp=80)
    assert safe_planet.override_patch.gold_floor_override == 180
    assert safe_planet.behavior_flags.get("survival_override_active") is not True

    low_hp_planet = handler.assess(strategies=("决议：娱乐星球",), gold=120, hp=30)
    assert low_hp_planet.behavior_flags["survival_override_active"] is True
    assert low_hp_planet.override_patch.gold_floor_override <= 20
    assert low_hp_planet.override_patch.suppress_reroll_below_target is False

    reached_planet = handler.assess(strategies=("决议：娱乐星球",), gold=185, hp=80)
    assert reached_planet.behavior_flags["gold_milestone_reached"] is True


def test_reroll_and_leveling_scenarios_and_guards(handler: InvestmentSpecialHandler):
    # 控制规模（上限 7 级）与成长基金（目标 9 级）叠加：硬上限 7 级钳制 target_level_override
    capped_lv5 = handler.assess(strategies=("成长基金", "控制规模"), level=5)
    assert capped_lv5.override_patch.target_level_override == 7
    assert capped_lv5.behavior_flags["max_level_cap"] == 7

    # 到达 7 级后自动禁用买经验
    capped_lv7 = handler.assess(strategies=("成长基金", "控制规模"), level=7)
    assert capped_lv7.override_patch.buy_exp_weight_mult == 0.0
    assert capped_lv7.override_patch.suppress_reroll_below_target is False
    assert capped_lv7.behavior_flags["level_cap_reached"] is True

    # 奋斗协议：健康血量高买经验权重，低血量自动触发停手守卫
    healthy = handler.assess(strategies=("奋斗协议",), hp=75)
    assert healthy.override_patch.buy_exp_weight_mult > 1.0
    assert not healthy.behavior_flags.get("buy_exp_hp_guard_triggered")

    danger = handler.assess(strategies=("奋斗协议",), hp=20)
    assert danger.override_patch.buy_exp_weight_mult == 0.0
    assert danger.behavior_flags["buy_exp_hp_guard_triggered"] is True

    # 长线利好 (1 金) + 高效决策 (0 金免刷)：取最低刷新费用 0
    reroll_mix = handler.assess(environments=("长线利好",), strategies=("高效决策",))
    assert reroll_mix.override_patch.reroll_cost_override == 0
    assert reroll_mix.override_patch.suppress_reroll_below_target is False

    # 躺平：禁用商店打开
    flat = handler.assess(strategies=("躺平",))
    assert flat.override_patch.combat_bidding_overrides["disable_shop_open"] is True
    assert flat.override_patch.suppress_reroll_below_target is True


def test_cost_tier_board_equipment_and_streak_scenarios(handler: InvestmentSpecialHandler):
    # 低费追星：青梅牛马 + 基层贡献
    low_cost = handler.assess(environments=("青梅牛马",), strategies=("基层贡献",))
    assert low_cost.cost_tier_bonuses[1] == pytest.approx(90.0)
    assert low_cost.override_patch.target_level_override == 5

    # 站位与场上锁定：终身雇佣 + 三五成群 + 全队的希望
    board_res = handler.assess(strategies=("终身雇佣", "三五成群", "全队的希望"))
    assert board_res.override_patch.combat_bidding_overrides["disable_field_low_score_sell"] is True
    assert "role_replacement_sell" in board_res.override_patch.combat_bidding_overrides["disable_actions"]
    assert board_res.behavior_flags["min_backline_units"] == 5
    assert board_res.behavior_flags["front_slot_1_carry_boost"] is True

    # 备战席冲突检测：人才济济 (>=8) + 人才空洞 (<=4)
    bench_conflict = handler.assess(strategies=("人才济济", "人才空洞"))
    assert bench_conflict.behavior_flags["bench_constraint_conflict"] is True
    assert any("冲突提示" in adv for adv in bench_conflict.advisories)

    # 最左格冲突检测：采购专员·彩 + 乱成一锅粥
    left_conflict = handler.assess(strategies=("采购专员·彩", "乱成一锅粥"))
    assert left_conflict.behavior_flags["leftmost_bench_conflict"] is True

    # 装备机制：融合召唤 + OOTD·金 冲突提示，入职礼包 / 空仓 / 回收计划 / 临时工合约
    eq_conflict = handler.assess(strategies=("融合召唤", "OOTD·金"))
    assert eq_conflict.behavior_flags["equipment_uniqueness_conflict"] is True

    eq_rules = handler.assess(strategies=("入职礼包", "空仓", "回收计划", "临时工合约"))
    assert eq_rules.behavior_flags["equip_exactly_two_items"] is True
    assert eq_rules.behavior_flags["keep_item_bar_empty"] is True
    assert eq_rules.behavior_flags["disassemble_on_sell"] is True
    assert eq_rules.behavior_flags["consume_duplicators_immediately"] is True

    # 连胜与特殊节点：深井角斗场 + 伟大征服 + 经济严重过热
    streak = handler.assess(environments=("深井角斗场",), strategies=("伟大征服",))
    assert streak.behavior_flags["winstreak_priority"] is True
    assert streak.behavior_flags["winstreak_gold_mult"] == 3
    assert streak.override_patch.gold_floor_override == 20


# =============================================================================
# 5. SpecialOverrideRegistry 钩子集成、列表查询、热重载与单例校验
# =============================================================================


def test_special_override_registry_hook_integration(handler: InvestmentSpecialHandler, tmp_path):
    empty_cfg = tmp_path / "empty_special_overrides.yaml"
    empty_cfg.write_text("schema_version: '1.0'\nrules: []\n", encoding="utf-8")

    registry = SpecialOverrideRegistry(config_path=empty_cfg)
    registry.register_environment_hook("*", handler.build_override_hook())

    ctx = SpecialOverrideContext(
        environments=("欢愉概念股", "8616"),
        strategies=("利息上调", "阿哈大悦"),
        stage="2-3",
        gold=60,
        hp=85,
        level=7,
    )
    resolved = registry.resolve(ctx)
    assert isinstance(resolved, ResolvedSpecialOverrides)
    assert resolved.interest_cap_override == 100
    assert resolved.gold_floor_override == 100
    assert "星神★阿哈" in resolved.preferred_roles
    assert resolved.role_score_bonuses["星神★阿哈"] == pytest.approx(40.0)
    assert resolved.combat_bidding_overrides["bond_biases"]["欢愉"] == pytest.approx(85.0)
    assert "env_8616_concept_elation" in resolved.matched_rule_ids
    assert "strat_8457_interest_rate_hike" in resolved.matched_rule_ids
    assert "strat_8254_aha_delighted" in resolved.matched_rule_ids

    # 直接调用 to_special_overrides 结果一致
    direct = handler.to_special_overrides(
        environments=("欢愉概念股",),
        strategies=("利息上调", "阿哈大悦"),
        stage="2-3",
        gold=60,
        hp=85,
        level=7,
    )
    assert direct.interest_cap_override == 100
    assert "星神★阿哈" in direct.preferred_roles


def test_list_rules_singleton_and_hot_reload(handler: InvestmentSpecialHandler, tmp_path):
    all_rules = handler.list_rules()
    env_rules = handler.list_rules(source_type="environment")
    strat_rules = handler.list_rules(source_type="strategy")
    econ_rules = handler.list_rules(category="economy_and_interest")
    assert len(all_rules) == len(env_rules) + len(strat_rules)
    assert len(env_rules) >= 55
    assert len(strat_rules) >= 170
    assert len(econ_rules) >= 15
    assert all(r.category == "economy_and_interest" for r in econ_rules)
    assert len(handler.get_categories_meta()) == 7

    # 单例验证
    reset_investment_special_handler()
    s1 = get_investment_special_handler()
    s2 = get_investment_special_handler()
    assert s1 is s2
    prev_ver = s1.rules_version
    s1.reload()
    assert s1.rules_version == prev_ver + 1

    # 基于 mtime_ns 的临时配置热重载验证
    custom_yaml = tmp_path / "high_impact_investment_rules.yaml"
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "rules": [
                    {
                        "rule_id": "test_hot_1",
                        "content_id": 999001,
                        "title": "测试环境甲",
                        "source_type": "environment",
                        "category": "economy_and_interest",
                        "impact_level": "high",
                        "official_description": "测试用",
                        "override_patch": {"interest_cap_override": 70},
                        "behavior_flags": {"hot_flag": 1},
                        "decision_notes": "初版",
                    }
                ],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    temp_handler = InvestmentSpecialHandler(data_dir=tmp_path)
    assert temp_handler.assess(environments=("测试环境甲",)).override_patch.interest_cap_override == 70

    # 修改文件并推进 mtime，验证自动热重载
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "rules": [
                    {
                        "rule_id": "test_hot_1",
                        "content_id": 999001,
                        "title": "测试环境甲",
                        "source_type": "environment",
                        "category": "economy_and_interest",
                        "impact_level": "critical",
                        "official_description": "测试用V2",
                        "override_patch": {"interest_cap_override": 120},
                        "behavior_flags": {"hot_flag": 2},
                        "decision_notes": "热更新版",
                    }
                ],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    future_ns = time.time_ns() + 2_000_000_000
    os.utime(custom_yaml, ns=(future_ns, future_ns))
    assert temp_handler.assess(environments=("测试环境甲",)).override_patch.interest_cap_override == 120
