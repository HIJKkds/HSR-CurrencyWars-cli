# -*- coding: utf-8 -*-
"""A:/YOLO/scripts/debug/evaluate_val.py - YOLO 验证集离线精度评测与可视化画框。"""
import sys, tempfile; from pathlib import Path; import yaml
try: from . import _common as C  # 兼容 `python <script>` 与 `import scripts.debug.<script>` 两种入口
except ImportError: import _common as C
from utils.image_io import imwrite_unicode

def evaluate_validation() -> int:
    """运行验证集评测（整体 / 各类别指标 + 逐图画框抽样）：成功返回 0，缺失或错误返回 1。"""; root = C.YOLO_ROOT
    prod = root / "runs" / "my_model" / "weights" / "best.pt"; model_path = C.resolve_weight(None, [prod, root / "weights" / "yolo11n.pt"])
    if not model_path.exists(): print(f"[Error] 未找到可用模型权重: {prod}"); return 1
    if model_path != prod: print(f"[!] 未检测到生产模型 {prod}，回退使用基模: {model_path}")
    dataset_dir = root / "my_dataset"; data_yaml, val_txt, labels_dir = dataset_dir / "data.yaml", dataset_dir / "val.txt", dataset_dir / "labels"
    eval_out_dir = root / "runs" / "eval_val_results"; eval_out_dir.mkdir(parents=True, exist_ok=True)
    C.banner("                  YOLO 验证集详细识别评估报告", [f"[*] 模型权重: {model_path}", f"[*] 配置文件: {data_yaml}", f"[*] 结果输出: {eval_out_dir}"], width=75)
    if not val_txt.exists(): print(f"[Error] 验证集索引文件缺失: {val_txt}"); return 1
    val_img_paths, needs_temp_yaml = C.index_images(dataset_dir)
    if not val_img_paths: print("[Error] 验证集有效图片数量为 0，无法进行评测！"); return 1
    print(f"[*] 验证集有效样本数: {len(val_img_paths)} 张"); model = C.load_model(model_path)
    # 1. Ultralytics 官方全量验证（原 data.yaml path 失效时构造临时自愈配置）
    eval_data_yaml, temp_ctx = data_yaml, None
    try:
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        if needs_temp_yaml or not Path(str(cfg.get("path", ""))).exists():
            temp_ctx = tempfile.TemporaryDirectory(); tmp_dir = Path(temp_ctx.name); (tmp_dir / "val.txt").write_text("\n".join(str(p.resolve()) for p in val_img_paths) + "\n", encoding="utf-8")
            cfg.update(path=str(dataset_dir.resolve()), val=str((tmp_dir / "val.txt").resolve())); eval_data_yaml = tmp_dir / "data.yaml"
            eval_data_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        metrics = model.val(data=str(eval_data_yaml), imgsz=960, split="val", project=str(root / "runs"), name="eval_val", exist_ok=True, verbose=False)
    finally:
        if temp_ctx is not None: temp_ctx.cleanup()
    C.print_metrics(metrics); C.print_class_table(metrics.box, model.names, C.count_labels(labels_dir, val_img_paths))
    # 2. 逐图实测抽样 + 画框保存（前 10 张与末张详细打印）
    print("\n【三、验证集逐图实测抽样与画框保存】")
    total_gt = total_dt = 0
    for idx, img_p in enumerate(val_img_paths, 1):
        gt_classes = [C.cls_name(model.names, cid) for cid in C.label_class_ids(labels_dir, img_p)]; res = model.predict(str(img_p), imgsz=960, conf=0.25, verbose=False)[0]
        if not imwrite_unicode(eval_out_dir / img_p.name, res.plot()): print(f"[Warning] 保存可视化画框图像失败: {eval_out_dir / img_p.name}")
        dets = [] if res.boxes is None else [f"{C.cls_name(model.names, int(b.cls[0]))}({float(b.conf[0]):.2f})" for b in res.boxes]
        total_gt, total_dt = total_gt + len(gt_classes), total_dt + len(dets)
        if idx <= 10 or idx == len(val_img_paths):
            print(f"[{idx:02d}/{len(val_img_paths):02d}] 图片: {img_p.name}\n       真实标注目标 ({len(gt_classes)} 个): {', '.join(gt_classes) if gt_classes else '无 (背景图)'}\n       模型预测检出 ({len(dets)} 个): {', '.join(dets) if dets else '未检出目标'}")
    if len(val_img_paths) > 10: print(f"       ... 其余 {len(val_img_paths) - 10} 张图片评估与画框完成，已保存至输出目录。")
    print(f"\n{'=' * 75}\n验证集评测完成！\n- 验证集真实目标总数: {total_gt} 个\n- 模型预测检出总数:   {total_dt} 个\n- 带有画框对比的可视化图片已保存至: {eval_out_dir}\n{'=' * 75}"); return 0

def main() -> None:
    """命令行入口（无必填参数，--help 正常退出）。"""; C.make_parser("YOLO 验证集离线精度详尽评测与可视化画框脚本").parse_args(); sys.exit(evaluate_validation())
if __name__ == "__main__": main()
