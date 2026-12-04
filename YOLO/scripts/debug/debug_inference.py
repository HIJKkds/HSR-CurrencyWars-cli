# -*- coding: utf-8 -*-
"""A:/YOLO/scripts/debug/debug_inference.py - YOLO 生产模型快速推理与可视化画框调试。"""
import sys; from pathlib import Path; from typing import Optional
try: from . import _common as C  # 兼容 `python <script>` 与 `import scripts.debug.<script>` 两种入口
except ImportError: import _common as C

def run_debug_inference(image_source: Optional[str] = None, weights_path: Optional[str] = None, conf_thresh: float = 0.25, imgsz: int = 960) -> int:
    """运行推理调试并保存检测画框结果：成功返回 0，失败返回 1。"""; root = C.YOLO_ROOT
    model_path = C.resolve_weight(weights_path, [root / "runs" / "my_model" / "weights" / "best.pt", root / "weights" / "yolo11n.pt", root / "weights" / "yolo26n.pt", root / "yolo11n.pt"])
    if not model_path.exists(): print(f"[Error] 未找到可用模型权重: {model_path}"); return 1
    C.banner("           YOLO 单图/样本推理调试 (Debug Inference)", [f"[*] 加载模型权重: {model_path}"], blank=False); model = C.load_model(model_path)
    if image_source:
        target_img: Optional[Path] = Path(image_source)
        if not target_img.exists(): print(f"[Error] 指定的图像路径不存在: {image_source}"); return 1
    else: target_img = C.pick_image(root / "my_dataset")
    if target_img is None: print("[Error] 未找到有效推理测试图像，请显式传入图片路径: python debug_inference.py <img_path>"); return 1
    print(f"[*] 推理目标图像: {target_img}"); detect_project = root / "runs" / "detect"; detect_project.mkdir(parents=True, exist_ok=True)
    results = model.predict(source=str(target_img), imgsz=imgsz, conf=conf_thresh, save=True, save_txt=False, project=str(detect_project), name="debug_inference", exist_ok=True, verbose=False)
    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0: print("\n[+] 检测完成！未检测到目标。"); continue
        print(f"\n[+] 检测完成！共检测到 {len(boxes)} 个目标:")
        for idx, box in enumerate(boxes, 1):
            x1, y1, x2, y2 = [int(v.item()) for v in box.xyxy[0]]
            print(f"  [{idx:>2}] 类别: {C.cls_name(model.names, int(box.cls[0].item())):<15} 置信度: {float(box.conf[0].item()):.2%} 坐标: [{x1}, {y1}, {x2}, {y2}]")
    print(f"\n[+] 可视化画框结果已保存至: {detect_project / 'debug_inference'}\n" + "=" * 65); return 0

def main() -> None:
    """命令行入口。"""; args = C.make_parser("YOLO 单图/样本推理调试工具", positional=True, infer=True).parse_args()
    sys.exit(run_debug_inference(image_source=args.image, weights_path=args.weights, conf_thresh=args.conf, imgsz=args.imgsz))
if __name__ == "__main__": main()
