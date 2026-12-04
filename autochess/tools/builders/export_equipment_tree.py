# -*- coding: utf-8 -*-
"""导出结构化装备合成树 JSON 与 Markdown 文档。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import DATA_DIR, PROJECT_ROOT, load_json, save_json, write_text
DOCS_DIR = PROJECT_ROOT / "docs"
def main():
    items = load_json(DATA_DIR / "equipment.json", []); groups = {"简易装备": {}, "钻石": {}, "进阶装备": {}, "星徽": {}, "其他": {}}
    for item in items:
        name = str(item.get("name", "")).strip(); cat = item.get("category", "")
        info = {"name": name, "category": cat, "description": item.get("description", ""), "source": item.get("source")}
        key = cat if cat in ("简易装备", "钻石", "进阶装备") else ("星徽" if "星徽" in cat else "其他")
        groups[key][name] = info
    basic_items, diamond_items, advanced_items, emblem_items = groups["简易装备"], groups["钻石"], groups["进阶装备"], groups["星徽"]
    base_item_names = ["轮滑鞋", "折叠小刀", "和平手枪", "幸运星", "生命之花", "量产型装甲", "以太钻头", "光能电池"]
    tree_by_base = {b: {} for b in base_item_names}; recipe_to_advanced = {}; advanced_to_recipe = {}
    for adv_name, info in advanced_items.items():
        src = str(info.get("source") or ""); parts = [p.strip() for p in src.split("+")] if "+" in src else []
        if len(parts) != 2: continue
        p1, p2 = parts[0], parts[1]
        recipe_to_advanced[f"{min(p1, p2)} + {max(p1, p2)}"] = adv_name; advanced_to_recipe[adv_name] = [p1, p2]
        if p1 in tree_by_base: tree_by_base[p1][p2] = adv_name
        if p2 in tree_by_base: tree_by_base[p2][p1] = adv_name
    special_recipes = {"红钻 + 蓝钻": {"name": "财富宝钻", "category": "宝石", "description": "提供金币并大幅提升战斗属性"}}
    tree = {"meta": {"version": "1.0", "description": "《崩坏：星穹铁道》货币战争玩法完整装备合成树", "total_basic_items": len(basic_items), "total_advanced_recipes": len(recipe_to_advanced), "total_emblems": len(emblem_items)}, "base_items": basic_items, "diamonds": diamond_items, "synthesis_tree_by_base_item": tree_by_base, "advanced_items": {name: {"name": name, "components": advanced_to_recipe.get(name, []), "description": info.get("description", ""), "category": info.get("category", "")} for name, info in advanced_items.items()}, "special_recipes": special_recipes, "emblems": emblem_items}
    out_json = DATA_DIR / "equipment_synthesis_tree.json"; save_json(out_json, tree, indent=2)
    print(f"成功保存装备合成树 JSON 到: {out_json}")
    print(f"基础散件数: {len(basic_items)}, 进阶装备配方数: {len(recipe_to_advanced)}, 星徽数: {len(emblem_items)}")
    lines = ["# 《崩坏：星穹铁道》货币战争 · 装备合成树速查表\n\n", "> **说明**：在对局中，将任意两件基础散件依次拖拽给同一角色，即可在角色身躯上直接融合成对应的进阶装备，省去弹窗确认。\n\n", "## 一、 8 种基础常规散件\n\n", "| 散件名称 | 基础属性与描述 |\n", "| :--- | :--- |\n"]
    for b_name in base_item_names: lines.append(f"| **{b_name}** | " + str(basic_items.get(b_name, {}).get("description", "无描述")).replace(chr(10), " ") + " |\n")
    lines += ["\n## 二、 8×8 装备合成矩阵图\n\n", "| 散件 | " + " | ".join(base_item_names) + " |\n", "| :---: | " + " | ".join([":---:"] * len(base_item_names)) + " |\n"]
    for row_item in base_item_names:
        cols = [tree_by_base.get(row_item, {}).get(ci, "—") for ci in base_item_names]
        lines.append(f"| **{row_item}** | " + " | ".join([f"**{x}**" if x != "—" else "—" for x in cols]) + " |\n")
    lines += ["\n## 三、 36 件进阶合成装备明细\n\n", "| 进阶装备名称 | 合成配方 (散件 A + 散件 B) | 效果描述 |\n", "| :--- | :---: | :--- |\n"]
    for adv_name, detail in tree["advanced_items"].items(): lines.append(f"| **{adv_name}** | " + (" + ".join(detail["components"]) if detail["components"] else "未知") + " | " + str(detail["description"]).replace(chr(10), "<br>") + " |\n")
    lines += ["\n## 四、 特殊钻石与星徽\n\n", "- **财富宝钻**：`红钻 + 蓝钻`（提供巨额金币与攻防加成）\n", "- **阵营/流派星徽**：由 `红钻`（阵营）或 `蓝钻`（流派）与各基础散件合成，使装备者获得对应羁绊。\n"]
    out_md = DOCS_DIR / "equipment_synthesis_tree.md"; write_text(out_md, "".join(lines))
    print(f"成功保存装备合成树 Markdown 文档到: {out_md}")
if __name__ == "__main__": main()
