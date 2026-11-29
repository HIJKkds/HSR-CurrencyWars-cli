# -*- coding: utf-8 -*-
"""
tools/export_equipment_tree.py - 导出结构化装备合成树 JSON与Markdown文档

功能：
1. 从 data/equipment.json 提取 8 种基础散件、2 种钻石、36 种进阶装备、宝石、以及星徽。
2. 构建清晰、直观、完整的两两合成树 (synthesis_tree) 以及反查表 (recipe_map)。
3. 保存至本地项目文件 data/equipment_synthesis_tree.json 与 docs/equipment_synthesis_tree.md。
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"

def main():
    eq_file = DATA_DIR / "equipment.json"
    with open(eq_file, "r", encoding="utf-8") as f:
        items = json.load(f)

    # 1. 基础散件与钻石
    basic_items = {}
    diamond_items = {}
    advanced_items = {}
    emblem_items = {}
    other_items = {}

    for item in items:
        cat = item.get("category", "")
        name = item.get("name", "").strip()
        desc = item.get("description", "")
        src = item.get("source")

        info = {
            "name": name,
            "category": cat,
            "description": desc,
            "source": src
        }

        if cat == "简易装备":
            basic_items[name] = info
        elif cat == "钻石":
            diamond_items[name] = info
        elif cat == "进阶装备":
            advanced_items[name] = info
        elif "星徽" in cat:
            emblem_items[name] = info
        else:
            other_items[name] = info

    # 2. 8 种基础常规散件列表
    base_item_names = [
        "轮滑鞋", "折叠小刀", "和平手枪", "幸运星",
        "生命之花", "量产型装甲", "以太钻头", "光能电池"
    ]

    # 3. 构建 8x8 合成矩阵与散件导向合成树
    # tree_by_base_item: { "轮滑鞋": { "轮滑鞋": "反重力皮靴", "折叠小刀": "...", ... } }
    tree_by_base = {b: {} for b in base_item_names}
    recipe_to_advanced = {} # "A + B": advanced_name
    advanced_to_recipe = {} # advanced_name: ["A", "B"]

    for adv_name, info in advanced_items.items():
        src = info.get("source")
        if src and "+" in src:
            parts = [p.strip() for p in src.split("+")]
            if len(parts) == 2:
                p1, p2 = parts[0], parts[1]
                recipe_key = f"{min(p1, p2)} + {max(p1, p2)}"
                recipe_to_advanced[recipe_key] = adv_name
                advanced_to_recipe[adv_name] = [p1, p2]

                if p1 in tree_by_base:
                    tree_by_base[p1][p2] = adv_name
                if p2 in tree_by_base:
                    tree_by_base[p2][p1] = adv_name

    # 特殊合成：红钻 + 蓝钻 -> 财富宝钻
    special_recipes = {
        "红钻 + 蓝钻": {
            "name": "财富宝钻",
            "category": "宝石",
            "description": "提供金币并大幅提升战斗属性"
        }
    }

    # 组装最终合成树 JSON
    synthesis_tree_data = {
        "meta": {
            "version": "1.0",
            "description": "《崩坏：星穹铁道》货币战争玩法完整装备合成树",
            "total_basic_items": len(basic_items),
            "total_advanced_recipes": len(recipe_to_advanced),
            "total_emblems": len(emblem_items)
        },
        "base_items": basic_items,
        "diamonds": diamond_items,
        "synthesis_tree_by_base_item": tree_by_base,
        "advanced_items": {
            name: {
                "name": name,
                "components": advanced_to_recipe.get(name, []),
                "description": info.get("description", ""),
                "category": info.get("category", "")
            }
            for name, info in advanced_items.items()
        },
        "special_recipes": special_recipes,
        "emblems": emblem_items
    }

    # 写入 JSON 文件
    out_json = DATA_DIR / "equipment_synthesis_tree.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(synthesis_tree_data, f, ensure_ascii=False, indent=2)

    print(f"成功保存装备合成树 JSON 到: {out_json}")
    print(f"基础散件数: {len(basic_items)}, 进阶装备配方数: {len(recipe_to_advanced)}, 星徽数: {len(emblem_items)}")

    # 同时生成 Markdown 图表文档方便查阅
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_md = DOCS_DIR / "equipment_synthesis_tree.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# 《崩坏：星穹铁道》货币战争 · 装备合成树速查表\n\n")
        f.write("> **说明**：在对局中，将任意两件基础散件依次拖拽给同一角色，即可在角色身躯上直接融合成对应的进阶装备，省去弹窗确认。\n\n")
        f.write("## 一、 8 种基础常规散件\n\n")
        f.write("| 散件名称 | 基础属性与描述 |\n")
        f.write("| :--- | :--- |\n")
        for b_name in base_item_names:
            desc = basic_items.get(b_name, {}).get("description", "无描述").replace("\n", " ")
            f.write(f"| **{b_name}** | {desc} |\n")

        f.write("\n## 二、 8×8 装备合成矩阵图\n\n")
        f.write("| 散件 | " + " | ".join(base_item_names) + " |\n")
        f.write("| :---: | " + " | ".join([":---:"] * len(base_item_names)) + " |\n")
        for row_item in base_item_names:
            cols = []
            for col_item in base_item_names:
                combined = tree_by_base.get(row_item, {}).get(col_item, "—")
                cols.append(f"**{combined}**" if combined != "—" else "—")
            f.write(f"| **{row_item}** | " + " | ".join(cols) + " |\n")

        f.write("\n## 三、 36 件进阶合成装备明细\n\n")
        f.write("| 进阶装备名称 | 合成配方 (散件 A + 散件 B) | 效果描述 |\n")
        f.write("| :--- | :---: | :--- |\n")
        for adv_name, detail in synthesis_tree_data["advanced_items"].items():
            comps = " + ".join(detail["components"]) if detail["components"] else "未知"
            desc = detail["description"].replace("\n", "<br>")
            f.write(f"| **{adv_name}** | {comps} | {desc} |\n")

        f.write("\n## 四、 特殊钻石与星徽\n\n")
        f.write("- **财富宝钻**：`红钻 + 蓝钻`（提供巨额金币与攻防加成）\n")
        f.write("- **阵营/流派星徽**：由 `红钻`（阵营）或 `蓝钻`（流派）与各基础散件合成，使装备者获得对应羁绊。\n")

    print(f"成功保存装备合成树 Markdown 文档到: {out_md}")

if __name__ == "__main__":
    main()
