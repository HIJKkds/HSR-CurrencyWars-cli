import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
import cv2
import numpy as np
from core.infra.action import ActionExecutor
from core.perception.recognizer import LiveGameRecognizer
from core.state_machine.context import PerceptionContext
from core.state_machine.arbiter import build_currency_war_state_machine


def _imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def main(image_paths=None):
    import argparse
    parser = argparse.ArgumentParser(description="诊断画面帧状态机识别结果")
    parser.add_argument("images", nargs="*", help="待诊断图片路径列表")
    args = parser.parse_args(image_paths) if image_paths is not None else parser.parse_args()

    recognizer = LiveGameRecognizer()
    arbiter = build_currency_war_state_machine()
    executor = ActionExecutor(dry_run=True)

    if args.images:
        existing_imgs = [Path(p) for p in args.images if Path(p).exists()]
    else:
        existing_imgs = []
        for candidate_dir in (
            ROOT_DIR / "captures" / "snapshots",
            ROOT_DIR / "captures" / "history",
            ROOT_DIR / "captures" / "test_samples",
        ):
            if candidate_dir.exists():
                found = sorted(list(candidate_dir.glob("*.png")))[:2]
                if found:
                    existing_imgs = found
                    break

    if not existing_imgs:
        print("[提示] 未找到待诊断图片，请通过命令行参数传入图片路径，例如: python -m tools.debug.diagnose_frames <path_to_image>")
        return

    print(f"共发现 {len(existing_imgs)} 张待诊断图片:")
    for img_path in existing_imgs:
        frame = _imread_unicode(img_path)
        if frame is None:
            continue
        report = recognizer.process_and_identify(frame, source_name=img_path.name)
        ctx = PerceptionContext.from_recognizer_report(frame, report)
        
        print('='*70)
        print(f"File: {img_path.name}")
        print(f"OCR snippet: {ctx.all_ocr_text[:120]}")
        counts = {d.get('class_name'): ctx.count_class(d.get('class_name')) for d in ctx.detections}
        print(f"Detections: {counts}")
        
        best_node, best_score, breakdowns = arbiter.evaluate_all(ctx)
        for sid, bd in breakdowns.items():
            conf = bd.get('confidence', 0.0)
            yolo_s = bd.get('yolo_score', 0.0)
            ocr_s = bd.get('ocr_score', 0.0)
            pen = bd.get('penalty', 0.0)
            kw = bd.get('best_keyword', '')
            print(f"  [{sid:15s}] conf={conf:.3f} | yolo={yolo_s:.2f} ocr={ocr_s:.2f} pen={pen:.2f} | kw='{kw}'")
        
        decided_id, win_node, score, _ = arbiter.decide(ctx)
        print(f"===> DECISION: {decided_id.value} (conf={score:.3f})")
        if win_node and hasattr(win_node, "step"):
            act = win_node.step(ctx, executor=executor)
            print(f"     Action result: type={act.action_type}, msg={act.message}")


if __name__ == "__main__":
    main()
