# -*- coding: utf-8 -*-
"""
tools/diagnose_state_machine.py - 状态机多模态逐样本诊断与可解释性分析工具

功能：
1. 支持传入单张实机图片 (--image) 或对样本库进行批量诊断评测 (--batch)；
2. 加载 optimal_weights.json 最优权重方案；
3. 输出详尽的置信度证据链表格 (YOLO分、OCR分、布局分、排他罚分、归一化权重)；
4. 验证在角色小图或视觉状态下 OCR 权重是否严格归零。
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import numpy as np

WORKING_DIR = Path(__file__).resolve().parents[2]
if str(WORKING_DIR) not in sys.path:
    sys.path.insert(0, str(WORKING_DIR))
from core.infra.config import config

from core.perception.recognizer import LiveGameRecognizer
from core.state_machine.context import PerceptionContext
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.base import StateID


def apply_weights_from_file(sm, weights_file: Path):
    """加载并注入最优权重参数"""
    if not weights_file.exists():
        return
    with open(weights_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    p = data.get("params", {})

    for sid, node in sm.nodes.items():
        if node.weight_config.enable_ocr:
            node.update_weights(
                w_yolo=p.get("w_yolo", 0.35),
                w_ocr=p.get("w_ocr", 0.45),
                w_layout=p.get("w_layout", 0.20),
                w_exclusion=p.get("w_exclusion", 0.50)
            )
        else:
            node.update_weights(
                w_yolo=p.get("vis_w_yolo", 0.70),
                w_ocr=0.0,
                w_layout=p.get("vis_w_layout", 0.30),
                w_exclusion=p.get("w_exclusion", 0.60)
            )


def _imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def diagnose_single_image(img_path: Path, recognizer: LiveGameRecognizer, sm, ground_truth: Optional[str] = None):
    """诊断分析单张图像"""
    frame = _imread_unicode(img_path)
    if frame is None:
        print(f"❌ 无法读取图片: {img_path}")
        return

    report = recognizer.process_and_identify(frame, source_name=img_path.name)
    if not report:
        print(f"❌ 识别流水线返回空报告: {img_path}")
        return
    ctx = PerceptionContext.from_recognizer_report(frame, report)

    best_node, best_score, breakdowns = sm.evaluate_all(ctx)
    decided_id = best_node.state_id.value if best_node and best_score >= sm.confidence_threshold else "unknown"

    print(f"\n================================================================================")
    print(f"诊断样本: {img_path.name} | 尺寸: {ctx.resolution[0]}x{ctx.resolution[1]}")
    if ground_truth:
        is_hit = (decided_id == ground_truth)
        hit_str = "✔ 正确" if is_hit else "✖ 错判"
        print(f"地面真值: [{ground_truth}]  ==>  裁决状态: [{decided_id}] ({hit_str})")
    else:
        print(f"状态机裁决状态: [{decided_id}] | 最高置信度: {best_score:.3f}")

    print(f"检出卡牌数(去重): {len(ctx.get_unique_cards('slot_shop'))} | YOLO目标总数: {len(ctx.detections)}")
    print(f"OCR提取概览: {ctx.all_ocr_text[:80]}...")
    print(f"--------------------------------------------------------------------------------")
    print(f"{'状态标识':<16} | {'置信度':<7} | {'YOLO分':<7} | {'OCR分':<7} | {'布局分':<7} | {'惩罚':<5} | {'OCR生效':<7} | 匹配关键词")
    print(f"--------------------------------------------------------------------------------")

    # 按置信度排序打印
    sorted_items = sorted(breakdowns.items(), key=lambda x: -x[1]["confidence"])
    for sid_str, bd in sorted_items:
        prefix = "★" if (best_node and sid_str == best_node.state_id.value) else " "
        ocr_enabled_str = "YES" if bd["eff_ocr_w"] > 0 else "NO(0.0)"
        kw = bd.get("best_keyword", "")
        print(f"{prefix} {sid_str:<14} | {bd['confidence']:<7.3f} | {bd['yolo_score']:<7.3f} | {bd['ocr_score']:<7.3f} | {bd['layout_score']:<7.3f} | {bd['penalty']:<5.2f} | {ocr_enabled_str:<7} | {kw}")


def main():
    parser = argparse.ArgumentParser(description="星型状态机多模态逐样本诊断工具")
    parser.add_argument("--image", type=str, default="", help="指定单张测试图片路径")
    parser.add_argument("--weights", type=str, default=str(WORKING_DIR / "core" / "state_machine" / "optimal_weights.json"))
    args = parser.parse_args()

    sm = build_currency_war_state_machine(confidence_threshold=0.55)
    weights_path = Path(args.weights)
    if weights_path.is_file():
        apply_weights_from_file(sm, weights_path)
        print(f"[配置] 已载入最优加权方案: {weights_path}")
    else:
        print(f"[配置] 采用状态机内置基准加权方案 (未找到指定权重文件: {weights_path})")

    recognizer = LiveGameRecognizer()

    if args.image:
        target_path = Path(args.image)
        if target_path.exists():
            diagnose_single_image(target_path, recognizer, sm)
        else:
            print(f"文件不存在: {target_path}")
    else:
        test_imgs = []
        for candidate_dir in (
            WORKING_DIR / "captures" / "snapshots",
            WORKING_DIR / "captures" / "test_samples",
            WORKING_DIR / "captures" / "history",
        ):
            if candidate_dir.exists():
                found = sorted(list(candidate_dir.glob("*.png")))[:3]
                if found:
                    test_imgs = found
                    break

        print(f"未指定 --image，自动选取 {len(test_imgs)} 张测试样本运行综合诊断:")
        for img_p in test_imgs:
            diagnose_single_image(img_p, recognizer, sm)


if __name__ == "__main__":
    main()
