# -*- coding: utf-8 -*-
"""逐帧诊断截图的状态机识别结果与动作输出。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, load_json, save_json, imread_unicode
ensure_paths(); import argparse
from core.infra.action import ActionExecutor; from core.perception.recognizer import LiveGameRecognizer
from core.state_machine.context import PerceptionContext; from core.state_machine.arbiter import build_currency_war_state_machine
ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
def main(image_paths=None):
    parser = argparse.ArgumentParser(description="诊断画面帧状态机识别结果"); parser.add_argument("images", nargs="*", help="待诊断图片路径列表"); args = parser.parse_args(image_paths) if image_paths is not None else parser.parse_args()
    recognizer, arbiter, executor = LiveGameRecognizer(), build_currency_war_state_machine(), ActionExecutor(dry_run=True)
    existing = [p for p in map(pathlib.Path, args.images) if p.exists()] if args.images else None
    if existing is None: existing = next((sorted(cd.glob("*.png"))[:2] for cd in (ROOT_DIR / "captures" / d for d in ("snapshots", "history", "test_samples")) if sorted(cd.glob("*.png"))), [])
    if not existing: print("[提示] 未找到待诊断图片，请通过命令行参数传入图片路径，例如: python -m tools.debug.diagnose_frames <path_to_image>"); return
    print(f"共发现 {len(existing)} 张待诊断图片:")
    for img_path in existing:
        if (frame := imread_unicode(img_path)) is None: continue
        report = recognizer.process_and_identify(frame, source_name=img_path.name); ctx = PerceptionContext.from_recognizer_report(frame, report)
        best_node, best_score, breakdowns = arbiter.evaluate_all(ctx)
        counts = {d.get("class_name"): ctx.count_class(d.get("class_name")) for d in ctx.detections}
        print("=" * 70); print(f"File: {img_path.name}"); print(f"OCR snippet: {ctx.all_ocr_text[:120]}"); print(f"Detections: {counts}")
        for sid, bd in breakdowns.items(): print(f"  [{sid:15s}] conf={bd.get('confidence', 0.0):.3f} | yolo={bd.get('yolo_score', 0.0):.2f} ocr={bd.get('ocr_score', 0.0):.2f} pen={bd.get('penalty', 0.0):.2f} | kw='{bd.get('best_keyword', '')}'")
        decided_id, win_node, score, _ = arbiter.decide(ctx)
        print(f"===> DECISION: {decided_id.value} (conf={score:.3f})")
        if win_node and hasattr(win_node, "step"): act = win_node.step(ctx, executor=executor); print(f"     Action result: type={act.action_type}, msg={act.message}")
if __name__ == "__main__":
    main()
