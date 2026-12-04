# -*- coding: utf-8 -*-
"""多模态状态权重网格寻优与鲁棒性探究。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, load_json, save_json
ensure_paths(); import argparse, random
from core.state_machine.context import PerceptionContext; from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID; WORKING_DIR = pathlib.Path(__file__).resolve().parents[2]
def build_context_from_entry(entry, drop_ocr_prob=0.0):
    ocr_tokens = [{"text": txt, "box": [], "conf": 0.9} for txt in entry.get("ocr_tokens", []) if not (drop_ocr_prob > 0.0 and random.random() < drop_ocr_prob)]
    dets = [{"class_name": cname, "conf": 0.85, "box": [0, 0, 100, 100], "center": (50, 50)} for cname, count in entry.get("class_counts", {}).items() for _ in range(count)]
    for i in range(entry.get("card_count", 0)): cx = 400 + i * 250; dets.append({"class_name": "slot_shop", "conf": 0.90, "box": [cx - 60, 300, cx + 60, 600], "center": (cx, 450)})
    return PerceptionContext(resolution=tuple(entry.get("resolution", (1920, 1080))), detections=dets, ocr_tokens=ocr_tokens, all_ocr_text=" ".join([t["text"] for t in ocr_tokens]), is_stable=True)
def evaluate_dataset_on_weights(samples, weight_params, drop_ocr_prob=0.0):
    sm = build_currency_war_state_machine(confidence_threshold=0.50)
    for sid, node in sm.nodes.items():
        w = (weight_params["w_yolo"], weight_params["w_ocr"], weight_params["w_layout"], weight_params.get("w_exclusion", 0.50)) if node.weight_config.enable_ocr else (weight_params.get("vis_w_yolo", 0.70), 0.0, weight_params.get("vis_w_layout", 0.30), weight_params.get("w_exclusion", 0.60))
        node.update_weights(w_yolo=w[0], w_ocr=w[1], w_layout=w[2], w_exclusion=w[3])
    correct_count = 0; total_margin = 0.0; valid_samples = 0
    for s in samples:
        gt = s.get("ground_truth")
        if not gt or gt == StateID.UNKNOWN.value: continue
        ctx = build_context_from_entry(s, drop_ocr_prob=drop_ocr_prob); best_node, best_score, breakdowns = sm.evaluate_all(ctx)
        scores = sorted([bd["confidence"] for bd in breakdowns.values()], reverse=True)
        total_margin += max(0.0, (scores[0] if len(scores) >= 1 else 0.0) - (scores[1] if len(scores) >= 2 else 0.0))
        if (best_node.state_id.value if best_node else StateID.UNKNOWN.value) == gt: correct_count += 1
        valid_samples += 1
    if valid_samples == 0: return 0.0, 0.0
    return correct_count / valid_samples, total_margin / valid_samples
def main():
    parser = argparse.ArgumentParser(description="多模态权重空间网格寻优与探究"); parser.add_argument("--cache-path", type=str, default=str(WORKING_DIR / "captures" / "sample_features_cache.json")); parser.add_argument("--output-weights", type=str, default=str(WORKING_DIR / "core" / "state_machine" / "optimal_weights.json")); args = parser.parse_args(); cache_file = pathlib.Path(args.cache_path)
    if cache_file.exists(): samples = load_json(cache_file)
    else:
        print(f"[提示] 未找到样本缓存文件: {cache_file}。正在自动生成基准验证集...")
        samples = [{"id": 1, "ground_truth": "strategy_select", "class_counts": {"slot_shop": 3, "btn_battle": 1, "btn_refresh": 1}, "card_count": 3, "ocr_tokens": ["投资策略", "选择投资策略", "重投"]}, {"id": 2, "ground_truth": "strategy_select", "class_counts": {"slot_shop": 3, "btn_battle": 1}, "card_count": 3, "ocr_tokens": ["策略", "出战"]},
                   {"id": 3, "ground_truth": "env_select", "class_counts": {"slot_shop": 3, "btn_battle": 1}, "card_count": 3, "ocr_tokens": ["投资环境", "环境刷新"]}, {"id": 4, "ground_truth": "supply", "class_counts": {"slot_shop": 5, "slot_bench": 2}, "card_count": 5, "ocr_tokens": ["补给", "加入备战席"]}, {"id": 5, "ground_truth": "encounter", "class_counts": {"slot_shop": 2, "btn_battle": 1}, "card_count": 2, "ocr_tokens": ["遭遇", "强敌", "普通"]},
                   {"id": 6, "ground_truth": "combat", "class_counts": {"slot_front": 3, "slot_bench": 2}, "card_count": 0, "ocr_tokens": ["第1波", "自动战斗"]}, {"id": 7, "ground_truth": "combat", "class_counts": {"slot_front": 1, "slot_bench": 4}, "card_count": 0, "ocr_tokens": ["准备", "出战"]},
                   {"id": 8, "ground_truth": "settlement", "class_counts": {"btn_battle": 1}, "card_count": 0, "ocr_tokens": ["战斗胜利", "点击空白处", "通关"]}, {"id": 9, "ground_truth": "lobby", "class_counts": {"btn_battle": 1}, "card_count": 0, "ocr_tokens": ["开始「货币战争」", "货币战争", "开始挑战"]}]
    print("=" * 50); print(f"启动多模态权重网格搜索与鲁棒性探究 | 样本数: {len(samples)}"); print("=" * 50); candidates = []
    for y_step in range(4, 13):
        for o_step in range(4, 13):
            w_y, w_o = round(y_step * 0.05, 2), round(o_step * 0.05, 2); w_l = round(1.0 - w_y - w_o, 2)
            if 0.10 <= w_l <= 0.40: candidates.append((w_y, w_o, w_l))
    print(f"已生成 {len(candidates)} 组严格归一化的三维候选权重组合。"); best_fitness = -1.0; best_config = None; results_log = []; vis_candidates = [(0.70, 0.30), (0.65, 0.35), (0.75, 0.25), (0.80, 0.20)]
    for (w_y, w_o, w_l) in candidates:
        for (vis_y, vis_l) in vis_candidates:
            w_params = {"w_yolo": w_y, "w_ocr": w_o, "w_layout": w_l, "vis_w_yolo": vis_y, "vis_w_layout": vis_l, "w_exclusion": 0.50}
            acc_clean, margin_clean = evaluate_dataset_on_weights(samples, w_params, drop_ocr_prob=0.0); acc_noisy, margin_noisy = evaluate_dataset_on_weights(samples, w_params, drop_ocr_prob=0.30)
            fitness = 0.50 * acc_clean + 0.25 * acc_noisy + 0.25 * min(1.0, margin_clean * 2.0)
            results_log.append({"params": w_params, "acc_clean": round(acc_clean, 4), "margin_clean": round(margin_clean, 4), "acc_noisy": round(acc_noisy, 4), "fitness": round(fitness, 4)})
            if fitness > best_fitness: best_fitness = fitness; best_config = results_log[-1]
    results_log.sort(key=lambda r: -r["fitness"]); print("\n------------------ Top 5 最佳权重方案对比 ------------------")
    print(f"{'排名':<4} | {'w_yolo':<7} | {'w_ocr':<7} | {'w_layout':<8} | {'纯净准确率':<10} | {'隔离裕量':<10} | {'抗噪准确率':<10} | {'综合得分':<8}" + "\n" + "-" * 80)
    for rank, item in enumerate(results_log[:5], 1):
        p = item["params"]
        print(f"#{rank:<3} | {p['w_yolo']:<7.2f} | {p['w_ocr']:<7.2f} | {p['w_layout']:<8.2f} | {item['acc_clean']*100:<9.1f}% | {item['margin_clean']:<10.3f} | {item['acc_noisy']*100:<9.1f}% | {item['fitness']:<8.4f}")
    opt_p = best_config["params"]; print(f"\n★ 最优权重方案确定:"
          f"\n  - 文本关联状态 (策略/环境/补给/大厅/结算): w_yolo={opt_p['w_yolo']:.2f}, w_ocr={opt_p['w_ocr']:.2f}, w_layout={opt_p['w_layout']:.2f}"
          f"\n  - 纯视觉与角色小图状态 (战斗/棋子身份):     w_yolo={opt_p['vis_w_yolo']:.2f}, w_ocr=0.00 (严格禁写), w_layout={opt_p['vis_w_layout']:.2f}"
          f"\n  - 排他性惩罚权重:                        w_exclusion={opt_p['w_exclusion']:.2f}\n  - 最佳综合适应度得分:                     {best_config['fitness']:.4f}")
    out_file = pathlib.Path(args.output_weights); save_json(out_file, best_config); print(f"已成功将最优配置保存至: {out_file}")
if __name__ == "__main__":
    main()
