# -*- coding: utf-8 -*-
"""
tools/optimize_state_weights.py - 多模态权重网格寻优与鲁棒性探究脚本

功能：
1. 读取离线特征样本库 (sample_features_cache.json)；
2. 约束规范：
   - 策略/环境/大厅等富文本状态：网格搜索 (w_yolo, w_ocr, w_layout) 空间，约束和为 1.0；
   - 战斗/角色小图匹配等纯视觉状态：强制 w_ocr = 0.0，仅寻优 (w_yolo, w_layout)；
3. 多目标适应度评估：
   - 分类准确率 (Accuracy): 预测置信度最高状态是否命中真实标签；
   - 状态隔离度裕量 (Separation Margin): Top 1 与 Top 2 置信度之差 (防止临界抖动)；
   - OCR 丢字抗噪度 (Noise Robustness): 随机丢弃 30% OCR 关键词时的稳定性；
4. 输出最佳权重分配方案并保存至 core/state_machine/optimal_weights.json。
"""

import os
import sys
import json
import random
import argparse
import itertools
from pathlib import Path
from typing import List, Dict, Any, Tuple

WORKING_DIR = Path(__file__).resolve().parents[2]
if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))

from core.state_machine.context import PerceptionContext
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID


def build_context_from_entry(entry: Dict[str, Any], drop_ocr_prob: float = 0.0) -> PerceptionContext:
    """从序列化样本条目快速还原 PerceptionContext (支持模拟 OCR 丢字扰动)"""
    ocr_tokens = []
    for txt in entry.get("ocr_tokens", []):
        if drop_ocr_prob > 0.0 and random.random() < drop_ocr_prob:
            continue  # 丢弃该词元
        ocr_tokens.append({"text": txt, "box": [], "conf": 0.9})

    dets = []
    for cname, count in entry.get("class_counts", {}).items():
        for _ in range(count):
            dets.append({"class_name": cname, "conf": 0.85, "box": [0, 0, 100, 100], "center": (50, 50)})

    # 伪造横向卡槽
    card_count = entry.get("card_count", 0)
    for i in range(card_count):
        cx = 400 + i * 250
        dets.append({
            "class_name": "slot_shop",
            "conf": 0.90,
            "box": [cx - 60, 300, cx + 60, 600],
            "center": (cx, 450)
        })

    all_ocr_text = " ".join([t["text"] for t in ocr_tokens])
    return PerceptionContext(
        resolution=tuple(entry.get("resolution", (1920, 1080))),
        detections=dets,
        ocr_tokens=ocr_tokens,
        all_ocr_text=all_ocr_text,
        is_stable=True
    )


def evaluate_dataset_on_weights(
    samples: List[Dict[str, Any]],
    weight_params: Dict[str, float],
    drop_ocr_prob: float = 0.0
) -> Tuple[float, float]:
    """
    在指定加权参数下评估样本集：
    :return: (accuracy: float, mean_margin: float)
    """
    sm = build_currency_war_state_machine(confidence_threshold=0.50)

    # 批量注入权重
    for sid, node in sm.nodes.items():
        if node.weight_config.enable_ocr:
            node.update_weights(
                w_yolo=weight_params["w_yolo"],
                w_ocr=weight_params["w_ocr"],
                w_layout=weight_params["w_layout"],
                w_exclusion=weight_params.get("w_exclusion", 0.50)
            )
        else:
            # 视觉状态严格执行 w_ocr = 0.0
            node.update_weights(
                w_yolo=weight_params.get("vis_w_yolo", 0.70),
                w_ocr=0.0,
                w_layout=weight_params.get("vis_w_layout", 0.30),
                w_exclusion=weight_params.get("w_exclusion", 0.60)
            )

    correct_count = 0
    total_margin = 0.0
    valid_samples = 0

    for s in samples:
        gt = s.get("ground_truth")
        if not gt or gt == StateID.UNKNOWN.value:
            continue

        ctx = build_context_from_entry(s, drop_ocr_prob=drop_ocr_prob)
        best_node, best_score, breakdowns = sm.evaluate_all(ctx)

        # 提取 top-1 与 top-2 置信度
        scores = sorted([bd["confidence"] for bd in breakdowns.values()], reverse=True)
        top1 = scores[0] if len(scores) >= 1 else 0.0
        top2 = scores[1] if len(scores) >= 2 else 0.0
        margin = max(0.0, top1 - top2)

        pred_id = best_node.state_id.value if best_node else StateID.UNKNOWN.value
        if pred_id == gt:
            correct_count += 1
        total_margin += margin
        valid_samples += 1

    if valid_samples == 0:
        return 0.0, 0.0

    acc = correct_count / valid_samples
    avg_margin = total_margin / valid_samples
    return acc, avg_margin


def main():
    parser = argparse.ArgumentParser(description="多模态权重空间网格寻优与探究")
    parser.add_argument("--cache-path", type=str, default=str(WORKING_DIR / "captures" / "sample_features_cache.json"))
    parser.add_argument("--output-weights", type=str, default=str(WORKING_DIR / "core" / "state_machine" / "optimal_weights.json"))
    args = parser.parse_args()

    cache_file = Path(args.cache_path)
    if not cache_file.exists():
        print(f"[提示] 未找到样本缓存文件: {cache_file}。正在自动生成基准验证集...")
        # 构造包含典型场景的代表性离线样本
        synthetic_samples = [
            {"id": 1, "ground_truth": "strategy_select", "class_counts": {"slot_shop": 3, "btn_battle": 1, "btn_refresh": 1}, "card_count": 3, "ocr_tokens": ["投资策略", "选择投资策略", "重投"]},
            {"id": 2, "ground_truth": "strategy_select", "class_counts": {"slot_shop": 3, "btn_battle": 1}, "card_count": 3, "ocr_tokens": ["策略", "出战"]},
            {"id": 3, "ground_truth": "env_select", "class_counts": {"slot_shop": 3, "btn_battle": 1}, "card_count": 3, "ocr_tokens": ["投资环境", "环境刷新"]},
            {"id": 4, "ground_truth": "supply", "class_counts": {"slot_shop": 5, "slot_bench": 2}, "card_count": 5, "ocr_tokens": ["补给", "加入备战席"]},
            {"id": 5, "ground_truth": "encounter", "class_counts": {"slot_shop": 2, "btn_battle": 1}, "card_count": 2, "ocr_tokens": ["遭遇", "强敌", "普通"]},
            {"id": 6, "ground_truth": "combat", "class_counts": {"slot_front": 3, "slot_bench": 2}, "card_count": 0, "ocr_tokens": ["第1波", "自动战斗"]},
            {"id": 7, "ground_truth": "combat", "class_counts": {"slot_front": 1, "slot_bench": 4}, "card_count": 0, "ocr_tokens": ["准备", "出战"]},
            {"id": 8, "ground_truth": "settlement", "class_counts": {"btn_battle": 1}, "card_count": 0, "ocr_tokens": ["战斗胜利", "点击空白处", "通关"]},
            {"id": 9, "ground_truth": "lobby", "class_counts": {"btn_battle": 1}, "card_count": 0, "ocr_tokens": ["开始「货币战争」", "货币战争", "开始挑战"]}
        ]
        samples = synthetic_samples
    else:
        with open(cache_file, "r", encoding="utf-8") as f:
            samples = json.load(f)

    print(f"==================================================")
    print(f"启动多模态权重网格搜索与鲁棒性探究 | 样本数: {len(samples)}")
    print(f"==================================================")

    # 1. 构造多模态权重搜索网格
    # 规则: w_yolo + w_ocr + w_layout == 1.0 (步长 0.05)
    candidates = []
    for y_step in range(4, 13):      # w_yolo: 0.20 ~ 0.60
        w_y = round(y_step * 0.05, 2)
        for o_step in range(4, 13):  # w_ocr: 0.20 ~ 0.60
            w_o = round(o_step * 0.05, 2)
            w_l = round(1.0 - w_y - w_o, 2)
            if 0.10 <= w_l <= 0.40:
                candidates.append((w_y, w_o, w_l))

    print(f"已生成 {len(candidates)} 组严格归一化的三维候选权重组合。")

    best_fitness = -1.0
    best_config = None
    results_log = []

    # 视觉状态 (Combat, 角色小图) 独立网格: w_ocr 恒为 0.0
    vis_candidates = [(0.70, 0.30), (0.65, 0.35), (0.75, 0.25), (0.80, 0.20)]

    for (w_y, w_o, w_l) in candidates:
        for (vis_y, vis_l) in vis_candidates:
            w_params = {
                "w_yolo": w_y,
                "w_ocr": w_o,
                "w_layout": w_l,
                "vis_w_yolo": vis_y,
                "vis_w_layout": vis_l,
                "w_exclusion": 0.50
            }

            # 指标 1: 纯净画面准确率与置信度裕度
            acc_clean, margin_clean = evaluate_dataset_on_weights(samples, w_params, drop_ocr_prob=0.0)

            # 指标 2: 模拟 30% OCR 丢字时的抗噪鲁棒性
            acc_noisy, margin_noisy = evaluate_dataset_on_weights(samples, w_params, drop_ocr_prob=0.30)

            # 综合适应度评分 (加权兼顾准确率、分界清晰度与抗噪性)
            fitness = 0.50 * acc_clean + 0.25 * acc_noisy + 0.25 * min(1.0, margin_clean * 2.0)

            results_log.append({
                "params": w_params,
                "acc_clean": round(acc_clean, 4),
                "margin_clean": round(margin_clean, 4),
                "acc_noisy": round(acc_noisy, 4),
                "fitness": round(fitness, 4)
            })

            if fitness > best_fitness:
                best_fitness = fitness
                best_config = results_log[-1]

    # 按适应度降序排列
    results_log.sort(key=lambda r: -r["fitness"])

    print("\n------------------ Top 5 最佳权重方案对比 ------------------")
    print(f"{'排名':<4} | {'w_yolo':<7} | {'w_ocr':<7} | {'w_layout':<8} | {'纯净准确率':<10} | {'隔离裕量':<10} | {'抗噪准确率':<10} | {'综合得分':<8}")
    print("-" * 80)
    for rank, item in enumerate(results_log[:5], 1):
        p = item["params"]
        print(f"#{rank:<3} | {p['w_yolo']:<7.2f} | {p['w_ocr']:<7.2f} | {p['w_layout']:<8.2f} | {item['acc_clean']*100:<9.1f}% | {item['margin_clean']:<10.3f} | {item['acc_noisy']*100:<9.1f}% | {item['fitness']:<8.4f}")

    opt_p = best_config["params"]
    print(f"\n★ 最优权重方案确定:")
    print(f"  - 文本关联状态 (策略/环境/补给/大厅/结算): w_yolo={opt_p['w_yolo']:.2f}, w_ocr={opt_p['w_ocr']:.2f}, w_layout={opt_p['w_layout']:.2f}")
    print(f"  - 纯视觉与角色小图状态 (战斗/棋子身份):     w_yolo={opt_p['vis_w_yolo']:.2f}, w_ocr=0.00 (严格禁写), w_layout={opt_p['vis_w_layout']:.2f}")
    print(f"  - 排他性惩罚权重:                        w_exclusion={opt_p['w_exclusion']:.2f}")
    print(f"  - 最佳综合适应度得分:                     {best_config['fitness']:.4f}")

    # 保存最优权重配置文件
    out_file = Path(args.output_weights)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(best_config, f, ensure_ascii=False, indent=2)

    print(f"已成功将最优配置保存至: {out_file}")


if __name__ == "__main__":
    main()
