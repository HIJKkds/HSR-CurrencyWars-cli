# CurrencyWar Season 2「入画奇航」用户人工数据与策略填表模板指南

> 本文档对应《全链路审计与可落地规划报告》中的 **U1–U6 用户人工填充任务**，每份模板均严格对齐代码真实解析契约（schema / 字段名 / 类型），直接照抄并填入真实赛季数据即可生效。

---

## 目录
1. [U1：Season 2 模板库与别名表补全清单](#u1season-2-模板库与别名表补全清单)
2. [U2：Label Studio 标注与 15 分类训练集回流命令](#u2label-studio-标注与-15-分类训练集回流命令)
3. [U3：奇遇伙伴变体 (`partner_variants.json`)、关卡调度 (`stage_schedule.json`) 与 `season_rules.yaml`](#u3奇遇伙伴变体-关卡调度与赛季规则)
4. [U4：主角光环 (`protagonist_halo_weights.json`)、特殊多选 (`special_multi_select_weights.json`)、织梦 (`dreamweave_weights.json`)](#u4新状态节点策略权重)
5. [U5：角色、羁绊、装备、投资环境/策略权重与账号练度 (`user_account_profile.json`)](#u5角色羁绊装备投资权重与账号练度)
6. [U6：特殊伙伴 / 特殊环境替代逻辑 (`special_overrides.yaml` + Python Hook 示例 + `runtime_modifiers_stub.yaml`)](#u6特殊伙伴--特殊环境替代逻辑)

---

## U1：Season 2 模板库与别名表补全清单

### 1. 目录与命名规范（必须严格遵守）
图库根目录：`YOLO/deep_metric/gallery/`（在 `autochess/` 下相对路径为 `../YOLO/deep_metric/gallery/`）

| 子目录 | 对应 YOLO 槽位 | 命名规范（兼容 `get_canonical_label()`） | 覆盖目标 |
|---|---|---|---|
| `characters/` | `slot_shop` (商店大图) | `<标准角色名>_v1.png`, `<标准角色名>_v2.png`（例：`大黑塔_v1.png`） | 61 名 Season 2 角色 + 至少 1 张 `empty_v1.png` |
| `characters_low/` | `slot_front` / `slot_bench` (场上/备战小图) | `<标准角色名>_v1.png`, `<标准角色名>_v2.png` | 61 名 Season 2 角色 + 至少 1 张 `empty_v1.png` |
| `items/` | `slot_item` (装备图标) | `<标准装备名>_v1.png`（例：`反重力皮靴_v1.png`） | 常用基础/进阶/特权/星徽装备 + 至少 1 张 `empty_v1.png` |

> **关键注意事项**：
> 1. 先移走或清空当前 90 张未命名的 `snapshot_20261117_*.png`（可先备份到外部目录）。
> 2. 已有 3,329 张候选切片位于 `autochess/captures\snapshots\crops\{slot_shop,slot_front,slot_bench}\`，可直接挑图重命名移入 `gallery/`；或使用修复后的采集脚本：
>    ```powershell
>    & "..\YOLO\.venv\Scripts\python.exe" tools/season_harvester.py --mode harvest --source autochess/captures\snapshots
>    ```
> 3. 整理完毕后删除旧特征缓存 `gallery_features*.npz` 并运行静态健康度校验（要求 `Errors: 0`）：
>    ```powershell
>    & "..\YOLO\.venv\Scripts\python.exe" main.py --validate-season
>    ```

### 2. 别名映射表 (`autochess/data\character_alias.json`)
格式为 `{"标准名": ["OCR常见错字或简称1", "简称2"]}`（同时需同步至 `YOLO/deep_metric\gallery\character_alias.json`）：
```json
{
  "大黑塔": ["黑塔", "大黑"],
  "反重力皮靴": ["反重力", "皮靴", "反重力靴"],
  "梦境交织星徽": ["梦境星徽", "梦境交织"]
}
```
> 可在控制台「偏好与工具」→「打开简称映射维护器」（`docs/abbreviation_name_tuner.html`）中可视化编辑。

---

## U2：Label Studio 标注与 15 分类训练集回流命令

### 1. 官方 15 类 YOLO 标签定义（严禁更改顺序与拼写）
```yaml
0: btn_battle        # 战斗/确认按钮
1: btn_refresh       # 刷新商店按钮
2: btn_buy_exp       # 购买经验按钮
3: num_gold          # 金币数值区
4: num_pop           # 人口/等级区
5: slot_front        # 上场角色卡槽
6: slot_bench        # 备战席卡槽
7: slot_shop         # 商店多选卡牌
8: slot_item         # 装备物品槽
9: drop_mineral      # 矿物掉落物
10: num_hp           # 生命值数值栏
11: num_stage        # 阶段数数值栏
12: slot_partner     # 奇遇伙伴栏
13: btn_auto_battle  # 自动战斗检测栏
14: slot_special_shop # 特殊商店栏
```

### 2. 导出转换命令（Label Studio JSON -> YOLO 15 类数据集）
从 Label Studio 导出 JSON 后，运行本轮新增的转换工具：
```powershell
& "..\YOLO\.venv\Scripts\python.exe" tools/dataset/export_label_studio_to_yolo15.py `
  --input captures/label_studio/export.json `
  --images-dir autochess/captures\snapshots `
  --output YOLO/my_dataset_v15 `
  --val-ratio 0.15
```
脚本会自动生成 `images/`、`labels/`、`train.txt`、`val.txt` 和 15 类 `data.yaml`。

---

## U3：奇遇伙伴变体、关卡调度与赛季规则

### 1. 奇遇伙伴变体表：`autochess/data\partner_variants.json`
用于开局 1-1 前或通过 `slot_partner` OCR 识别奇遇伙伴及变体，识别结果会自动写入 `GLOBAL_MATCH_STATE.partner` 并触发 `special_overrides.yaml` 规则。

```json
{
  "schema_version": "1.0",
  "by_variant_id": {
    "feifeihu_1": {
      "partner_name": "绯绯狐",
      "display_label": "绯绯狐1号",
      "effect_keywords": ["绯绯狐", "利息上限", "60"],
      "decision_profile": "economy",
      "notes": "示例：利息上限提升型变体"
    },
    "feifeihu_2": {
      "partner_name": "绯绯狐",
      "display_label": "绯绯狐2号",
      "effect_keywords": ["绯绯狐", "免费刷新"],
      "decision_profile": "reroll",
      "notes": "示例：免费刷新型变体"
    }
  }
}
```

### 2. 阶段节点调度表：`autochess/data\stage_schedule.json`
用于协助 `SUPPLY`（补给）与 `ARMAMENT_BOX`（装备箱）精确分流（格式 `"X-Y"`）：

```json
{
  "schema_version": "1.0",
  "supply_stages": ["1-3", "2-3", "3-3"],
  "boss_stages": ["1-6", "2-6", "3-6"],
  "encounter_stages": ["1-4", "2-4", "3-4"]
}
```

### 3. 赛季核心规则：`autochess/assets\seasons\season_2\season_rules.yaml`
补充 `partners` 与 `high_cost_support_roles` 段落：

```yaml
partners:
  绯绯狐:
    category: economy
    description: "经济/利息类奇遇伙伴"
  阿哈:
    category: combat
    description: "特殊机制类奇遇伙伴"

high_cost_support_roles:
  - "星期日"
  - "知更鸟"
  - "阮·梅"
  - "藿藿"
```

---

## U4：新状态节点策略权重

### 1. 主角光环权重：`autochess/data\protagonist_halo_weights.json`
`ProtagonistSelectStateNode` 依据 `by_title` 评估光环得分，若最高分 ≥ `default_satisfactory_weight` (默认 80.0) 则直接选择，否则考虑刷新。

```json
{
  "schema_version": "1.0",
  "type": "protagonist_halos",
  "default_satisfactory_weight": 80.0,
  "total_count": 2,
  "by_title": {
    "星穹主宰": {
      "halo_id": "halo_001",
      "tier": "T0",
      "weight": 95.0,
      "suitable_roles": ["大黑塔", "阿格莱雅"],
      "suitable_bonds": ["智识", "开拓银轨"],
      "description": "场上主C造成伤害大幅提升",
      "notes": "示例：T0通用强力输出光环"
    },
    "稳健生息": {
      "halo_id": "halo_002",
      "tier": "T1",
      "weight": 82.0,
      "suitable_roles": ["砂金", "藿藿"],
      "suitable_bonds": ["存护"],
      "description": "每回合回复生命并提供护盾",
      "notes": "示例：保血过渡光环"
    }
  }
}
```

### 2. 特殊多选权重：`autochess/data\special_multi_select_weights.json`
覆盖列车商店（定价 + 权重）、特殊装备选择覆写与安全退出面板关键词：

```json
{
  "schema_version": "1.0",
  "train_shop": {
    "trigger_keywords": ["列车", "瓦尔特", "三月七", "星期日", "姬子启行", "启行"],
    "by_title": {
      "特权赋予卡": {
        "price": 4,
        "weight": 95.0,
        "aliases": ["特权卡", "赋予卡"],
        "description": "赋予指定角色特权效果",
        "notes": "高优先级必买"
      },
      "高级装备箱": {
        "price": 3,
        "weight": 82.0,
        "aliases": ["装备箱"],
        "description": "自选成装",
        "notes": "缺装备时优先"
      }
    }
  },
  "equipment_overrides": {
    "by_title": {
      "反重力皮靴": {
        "weight": 92.0,
        "notes": "速度流主C核心装备"
      }
    }
  },
  "ignored_panels": {
    "keywords": ["翡翠", "黑市", "翡翠黑市"]
  }
}
```

### 3. 织梦（梦境交织）单角色权重：`autochess/data\dreamweave_weights.json`
替换当前全 `80.0` 占位值为真实区分度权重：

```json
{
  "schema_version": "1.0",
  "emblem_keywords": ["梦境交织星徽", "梦境交织"],
  "default_unlisted_weight": 50.0,
  "by_role": {
    "黄泉": { "weight": 96.0, "notes": "第一优先级主C" },
    "黑天鹅": { "weight": 88.0, "notes": "持续伤害核心" },
    "花火": { "weight": 82.0, "notes": "拉条产点辅助" },
    "长夜月": { "weight": 78.0, "notes": "副C" },
    "大丽花": { "weight": 75.0, "notes": "功能位" }
  }
}
```

---

## U5：角色、羁绊、装备、投资权重与账号练度

### 1. 常用权重文件快速索引
| 文件路径 | 推荐编辑方式 | 核心调权字段 |
|---|---|---|
| `data/characters.json` | 文本编辑器 / Web 面板 | `base_score`、`cost`、`preferred_items`、`position` (`front`/`back`) |
| `data/bonds.json` | 文本编辑器 / Web 面板 | `base_weight`、`thresholds` |
| `data/equipment_weights.json` | 文本编辑器 | `weight`、`tier`、`suitable_roles`（当前 44/189，需补全常用特权/星徽/羁绊装备） |
| `data/investment_environment_weights.json` | 浏览器打开 `docs/investment_environment_tuner.html` | `tier` (`T0`~`T3`)、`weight` |
| `data/investment_strategy_weights.json` | 浏览器打开 `docs/investment_strategy_tuner.html` | `tier` (`T0`~`T3`)、`weight` |

### 2. 个人账号练度档案：`autochess/data\user_account_profile.json`
请删除 `__template_*__` 占位键，按个人号真实角色练度填写（键名必须与 `data/characters.json` 标准名一致）：

```json
{
  "schema_version": "1.0",
  "default_unowned_transition_multiplier": 0.35,
  "default_owned_multiplier": 1.0,
  "characters": {
    "大黑塔": {
      "owned": true,
      "eidolon": 2,
      "signature_lightcone": true,
      "investment_score": 1.4
    },
    "黄泉": {
      "owned": true,
      "eidolon": 2,
      "signature_lightcone": true,
      "investment_score": 1.35
    },
    "流萤": {
      "owned": false,
      "eidolon": 0,
      "signature_lightcone": false,
      "investment_score": 0.5
    }
  }
}
```

---

## U6：特殊伙伴 / 特殊环境替代逻辑

### 1. 声明式覆盖规则：`autochess/data\special_overrides.yaml`
将规则写入 `rules:` 列表并设 `enabled: true`，系统按 `priority` 升序自动叠加生效：

```yaml
schema_version: "1.0"
rules:
  - rule_id: "partner_feifeihu_interest_60"
    enabled: true
    priority: 10
    when:
      partner_names: ["绯绯狐"]
      partner_variants: ["feifeihu_1"]
      stages: ["1-", "2-"]
      min_hp: 40
    overrides:
      gold_floor_override: 60
      interest_cap_override: 60
      target_level_override: 9
      suppress_reroll_below_target: true
      buy_exp_weight_mult: 1.3
      dialogue_tag_weights:
        "金币": 65.0
        "利息": 70.0

  - rule_id: "env_no_sell_core_carry"
    enabled: true
    priority: 20
    when:
      environments: ["黄金与机械"]
    overrides:
      role_score_bonuses:
        "大黑塔": 35.0
      preferred_roles: ["大黑塔", "知更鸟"]
      forbidden_roles: []
      combat_bidding_overrides:
        disable_field_low_score_sell: true
        protected_roles: ["大黑塔"]
      supply_priority_keywords:
        "星徽": 65.0
        "反重力皮靴": 45.0
      special_multi_select_preferences:
        dreamweave_role_weights:
          "黄泉": 120.0
        ranger_preferred_roles: ["黄泉"]
```

### 2. Python 复杂替代逻辑 Hook 示例（可选）
当 YAML 声明式条件不足以表达动态逻辑（例如根据当前场上星级、血量曲线、回合数联合决策）时，可在自定义模块中注册 Hook：

```python
from core.decision.special_overrides import (
    OverrideContext,
    OverridePatch,
    register_partner_hook,
    register_environment_hook,
)

@register_partner_hook("阿哈", priority=50)
def aha_special_logic(ctx: OverrideContext) -> OverridePatch:
    """示例：血量低于 40 时解除刷店抑制并提高保命角色权重。"""
    if ctx.hp is not None and ctx.hp < 40:
        return OverridePatch(
            suppress_reroll_below_target=False,
            gold_floor_override=10,
            role_score_bonuses={"砂金": 40.0, "藿藿": 35.0},
            combat_bidding_overrides={"disable_field_low_score_sell": True},
        )
    return OverridePatch()

@register_environment_hook("星际和平投资", priority=60)
def ipc_env_logic(ctx: OverrideContext) -> OverridePatch:
    """示例：在 2-1 之前拉高留钱底线吃满利息。"""
    if ctx.stage_str.startswith("1-"):
        return OverridePatch(gold_floor_override=50, buy_exp_weight_mult=0.8)
    return OverridePatch()
```

### 3. 数值算子表：`autochess/data\runtime_modifiers_stub.yaml`
用于给投资环境 / 投资策略补充轻量静态数值修正（`interest_cap_delta`、`min_spend_gold_floor`、`buy_exp_weight_mult`、`role_bonus` 等）：

```yaml
environment_modifiers:
  "星际和平投资":
    interest_cap_delta: 10
    min_spend_gold_floor: 50
    buy_exp_weight_mult: 1.1

strategy_modifiers:
  "长线复利":
    interest_cap_delta: 10
    min_spend_gold_floor: 50
```
