# -*- coding: utf-8 -*-
"""状态机多模态逐样本诊断与可解释性分析工具。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, load_json, save_json, imread_unicode
ensure_paths(); import argparse
from core.infra.config import config
from core.perception.recognizer import LiveGameRecognizer; from core.state_machine.context import PerceptionContext
from core.state_machine.arbiter import build_currency_war_state_machine; from core.state_machine.base import StateID; WORKING_DIR = pathlib.Path(__file__).resolve().parents[2]
def apply_weights_from_file(sm, weights_file: pathlib.Path):
    if not weights_file.exists(): return
    p = load_json(weights_file).get("params", {})
    for sid, node in sm.nodes.items():
        w = (p.get("w_yolo", 0.35), p.get("w_ocr", 0.45), p.get("w_layout", 0.20), p.get("w_exclusion", 0.50)) if node.weight_config.enable_ocr else (p.get("vis_w_yolo", 0.70), 0.0, p.get("vis_w_layout", 0.30), p.get("w_exclusion", 0.60))
        node.update_weights(w_yolo=w[0], w_ocr=w[1], w_layout=w[2], w_exclusion=w[3])
def diagnose_single_image(img_path: pathlib.Path, recognizer, sm, ground_truth=None):
    if (frame := imread_unicode(img_path)) is None: print(f"❌ 无法读取图片: {img_path}"); return
    if not (report := recognizer.process_and_identify(frame, source_name=img_path.name)): print(f"❌ 识别流水线返回空报告: {img_path}"); return
    ctx = PerceptionContext.from_recognizer_report(frame, report); best_node, best_score, breakdowns = sm.evaluate_all(ctx)
    decided_id = best_node.state_id.value if best_node and best_score >= sm.confidence_threshold else "unknown"
    head = f"\n{'=' * 80}\n诊断样本: {img_path.name} | 尺寸: {ctx.resolution[0]}x{ctx.resolution[1]}\n"
    head += f"地面真值: [{ground_truth}]  ==>  裁决状态: [{decided_id}] ({'✔ 正确' if decided_id == ground_truth else '✖ 错判'})" if ground_truth else f"状态机裁决状态: [{decided_id}] | 最高置信度: {best_score:.3f}"
    print(head + f"\n检出卡牌数(去重): {len(ctx.get_unique_cards('slot_shop'))} | YOLO目标总数: {len(ctx.detections)}\nOCR提取概览: {ctx.all_ocr_text[:80]}...")
    print("-" * 80 + f"\n{'状态标识':<16} | {'置信度':<7} | {'YOLO分':<7} | {'OCR分':<7} | {'布局分':<7} | {'惩罚':<5} | {'OCR生效':<7} | 匹配关键词\n" + "-" * 80)
    for sid_str, bd in sorted(breakdowns.items(), key=lambda x: -x[1]["confidence"]):
        print(f"{'★' if (best_node and sid_str == best_node.state_id.value) else ' '} {sid_str:<14} | {bd['confidence']:<7.3f} | {bd['yolo_score']:<7.3f} | {bd['ocr_score']:<7.3f} | {bd['layout_score']:<7.3f} | {bd['penalty']:<5.2f} | {({'YES' if bd['eff_ocr_w'] > 0 else 'NO(0.0)'}):<7} | {bd.get('best_keyword', '')}")
def main():
    parser = argparse.ArgumentParser(description="星型状态机多模态逐样本诊断工具"); parser.add_argument("--image", type=str, default="", help="指定单张测试图片路径"); parser.add_argument("--weights", type=str, default=str(WORKING_DIR / "core" / "state_machine" / "optimal_weights.json")); args = parser.parse_args()
    sm = build_currency_war_state_machine(confidence_threshold=0.55); weights_path = pathlib.Path(args.weights); recognizer = LiveGameRecognizer()
    if weights_path.is_file(): apply_weights_from_file(sm, weights_path); print(f"[配置] 已载入最优加权方案: {weights_path}")
    else: print(f"[配置] 采用状态机内置基准加权方案 (未找到指定权重文件: {weights_path})")
    if args.image: target_path = pathlib.Path(args.image); diagnose_single_image(target_path, recognizer, sm) if target_path.exists() else print(f"文件不存在: {target_path}")
    else:
        test_imgs = next((sorted((WORKING_DIR / "captures" / d).glob("*.png"))[:3] for d in ("snapshots", "test_samples", "history") if sorted((WORKING_DIR / "captures" / d).glob("*.png"))), [])
        print(f"未指定 --image，自动选取 {len(test_imgs)} 张测试样本运行综合诊断:")
        for img_p in test_imgs: diagnose_single_image(img_p, recognizer, sm)
if __name__ == "__main__":
    main()
