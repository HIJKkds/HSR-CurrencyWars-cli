# -*- coding: utf-8 -*-
"""样本集多模态感知特征批处理提取与离线缓存器。"""
from __future__ import annotations
import argparse, pathlib, sys
from collections import Counter
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, imread_unicode, save_json
ensure_paths()
WORKING_DIR = pathlib.Path(__file__).resolve().parents[2]; logger = get_logger("FeatureExtractor")
def infer_ground_truth_label(c_counts, ocr_text, card_count, file_name):
    from core.state_machine.base import StateID
    ocr_lower = ocr_text.lower(); no_shop = c_counts.get("slot_shop", 0) == 0
    if any(k in ocr_lower for k in ["开始「货币战争」", "货币战争", "开始挑战", "开启挑战", "进入探索"]) and no_shop: return StateID.LOBBY.value
    if any(k in ocr_lower for k in ["战斗胜利", "通关", "胜利", "领取奖励", "点击空白处"]) and no_shop: return StateID.SETTLEMENT.value
    if any(k in ocr_lower for k in ["投资环境", "环境刷新", "选择投资环境", "环境"]) and card_count in [2, 3]: return StateID.ENV_SELECT.value
    if any(k in ocr_lower for k in ["投资策略", "选择投资策略", "刷新策略", "剩余刷新", "策略", "重投"]) and card_count in [2, 3]: return StateID.STRATEGY_SELECT.value
    if any(k in ocr_lower for k in ["遭遇", "选择敌人", "强敌", "难度", "普通"]) and card_count == 2: return StateID.ENCOUNTER.value
    if (any(k in ocr_lower for k in ["补给", "招募", "加入备战席"]) or card_count >= 4) and c_counts.get("slot_front", 0) == 0: return StateID.SUPPLY.value
    if (c_counts.get("slot_front", 0) >= 1 or c_counts.get("slot_bench", 0) >= 1) and no_shop: return StateID.COMBAT.value
    if card_count == 3: return StateID.STRATEGY_SELECT.value
    return StateID.UNKNOWN.value
def collect_sample_paths(sample_dirs, max_samples=100):
    exts = [".png", ".jpg", ".jpeg", ".bmp"]; all_imgs = [p for sdir in sample_dirs for p in sorted(sdir.glob("*")) if p.is_file() and p.suffix.lower() in exts and "crop" not in p.name.lower() and "thumb" not in p.name.lower()]
    return [all_imgs[int(i * len(all_imgs) / max_samples)] for i in range(max_samples)] if len(all_imgs) > max_samples else all_imgs
def main():
    ap = argparse.ArgumentParser(description="提取样本集多模态特征并缓存")
    ap.add_argument("--max-samples", type=int, default=40, help="最大抽样数量")
    ap.add_argument("--output", type=str, default=str(WORKING_DIR / "captures" / "sample_features_cache.json"), help="输出缓存文件")
    args = ap.parse_args(); from core.infra.config import get_yolo_home; yolo_dir = get_yolo_home()
    from core.perception.recognizer import LiveGameRecognizer; from core.state_machine.context import PerceptionContext
    img_paths = collect_sample_paths([WORKING_DIR / "captures" / "history", WORKING_DIR / "captures" / "test_samples", yolo_dir / "my_dataset" / "images" / "val"], max_samples=args.max_samples)
    logger.info(f"成功筛选出 {len(img_paths)} 张代表性样本图片，准备启动多模态模型提取特征..."); recognizer = LiveGameRecognizer(); cached_dataset = []
    for idx, img_path in enumerate(img_paths, 1):
        try:
            if (frame := imread_unicode(img_path)) is None: continue
            ctx = PerceptionContext.from_recognizer_report(frame, recognizer.process_and_identify(frame, source_name=img_path.name))
            c_counts = dict(Counter(str(d.get("class_name")) for d in ctx.detections if d.get("class_name")))
            card_count = len(ctx.get_unique_cards("slot_shop")); all_text = ctx.all_ocr_text
            gt_label = infer_ground_truth_label(c_counts, all_text, card_count, img_path.name)
            cached_dataset.append({"id": idx, "file_name": img_path.name, "file_path": str(img_path), "resolution": list(ctx.resolution), "ground_truth": gt_label, "class_counts": c_counts, "card_count": card_count, "all_ocr_text": all_text, "ocr_tokens": [t["text"] for t in ctx.ocr_tokens if t.get("text")], "detections_summary": [{"class_name": d.get("class_name"), "conf": round(float(d.get("conf", 0.0)), 3)} for d in ctx.detections]})
            logger.info(f"[{idx}/{len(img_paths)}] 提取完成: {img_path.name} -> 推断真值: {gt_label} (卡槽数: {card_count}, 检出类别: {list(c_counts.keys())})")
        except Exception as e:
            logger.warning(f"处理样本 {img_path.name} 异常: {e}")
    save_json(pathlib.Path(args.output), cached_dataset, indent=2); logger.info(f"🎉 特征提取完毕！已成功保存 {len(cached_dataset)} 条样本特征至: {args.output}")
if __name__ == "__main__":
    main()
