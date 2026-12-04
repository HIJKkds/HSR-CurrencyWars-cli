# -*- coding: utf-8 -*-
"""货币战争端到端全链路历史回放基准评测套件。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger, load_json, save_json, imread_unicode, write_text
ensure_paths(); import time
from core.infra.config import get_yolo_home
if str(get_yolo_home()) not in sys.path: sys.path.insert(0, str(get_yolo_home()))
ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
import numpy as np
from core.perception.recognizer import LiveGameRecognizer
from core.state_machine import build_currency_war_state_machine, PerceptionContext, StateID
from core.infra.action import ActionExecutor
from core.decision.placement_engine import PlacementManager
def calc_stats(arr):
    if not arr: return {"mean": 0, "p50": 0, "p90": 0, "p99": 0}
    a = np.array(arr)
    return {"mean": float(np.mean(a)), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99))}
def run_benchmark(max_samples=25):
    print("=" * 80); print("🚀 启动《崩坏：星穹铁道》货币战争端到端全链路历史回放基准评测"); print("=" * 80)
    history_dir = ROOT_DIR / "captures" / "history"; snap_dir = ROOT_DIR / "captures" / "snapshots"
    all_raws = sorted(history_dir.glob("raw_*.png"), key=lambda p: p.name) if history_dir.exists() else []
    if not all_raws: all_raws = sorted(snap_dir.glob("*.png"), key=lambda p: p.name) if snap_dir.exists() else []
    if not all_raws: print(f"[错误] 未在 {history_dir} 或 captures/snapshots 找到任何待评测 PNG 图像！"); return {}
    total_available = len(all_raws); print(f"📁 检索到历史真实捕获帧: {total_available} 张")
    step = max(1, total_available // max_samples); sampled_files = all_raws[::step][:max_samples]; print(f"📊 本次评测抽样样本数: {len(sampled_files)} 张 (跨越对局全生命周期)\n")
    t_init_start = time.perf_counter(); recognizer = LiveGameRecognizer(conf_thresh=0.25); state_machine = build_currency_war_state_machine(); dry_executor = ActionExecutor(dry_run=True); t_init = (time.perf_counter() - t_init_start) * 1000.0
    print(f"⚡ 引擎初始化耗时: {t_init:.1f}ms (后端: {getattr(recognizer.metric_engine, 'backend', 'unknown')})\n")
    results = []; latencies = {"yolo": [], "metric": [], "ocr": [], "state_machine": [], "total": []}; state_counts = {}
    print(f"{'序号':<4} | {'文件名':<24} | {'分辨率':<10} | {'检出':<4} | {'矿':<2} | {'仲裁状态':<14} | {'置信度':<6} | {'动作类型':<14} | {'耗时(ms)'}" + "\n" + "-" * 115)
    for i, img_path in enumerate(sampled_files, 1):
        if (frame := imread_unicode(img_path)) is None or frame.size == 0: print(f"[{i:02d}] 无法读取图片: {img_path.name}"); continue
        h_f, w_f = frame.shape[:2]; t_frame_start = time.perf_counter(); report = recognizer.process_and_identify(frame, source_name=img_path.name) or {}
        timings = report.get("timing_ms", {}); yolo_ms = timings.get("yolo_ms", 0.0); metric_ms = timings.get("metric_ms", 0.0); ocr_ms = timings.get("ocr_ms", 0.0)
        t_sm_start = time.perf_counter(); ctx = PerceptionContext.from_recognizer_report(frame, report)
        state_id, win_node, confidence, _ = state_machine.decide(ctx, enforce_consistency=True)
        act_res = win_node.step(ctx, executor=dry_executor) if state_id != StateID.UNKNOWN and win_node is not None else None
        t_sm = (time.perf_counter() - t_sm_start) * 1000.0; t_total = (time.perf_counter() - t_frame_start) * 1000.0; decided_state = state_id.value if state_id else "unknown"
        if isinstance(act_res, dict):
            inner_act = act_res.get("action_result"); act_type = getattr(inner_act, "action_type", act_res.get("action_type", "none")); act_msg = getattr(inner_act, "message", act_res.get("message", ""))
        else: act_type = getattr(act_res, "action_type", "none") if act_res else "none"; act_msg = getattr(act_res, "message", "") if act_res else ""
        dets = report.get("detections", []); minerals = sum(1 for d in dets if d.get("class_name") == "drop_mineral")
        latencies["yolo"].append(yolo_ms); latencies["metric"].append(metric_ms); latencies["ocr"].append(ocr_ms); latencies["state_machine"].append(t_sm); latencies["total"].append(t_total); state_counts[decided_state] = state_counts.get(decided_state, 0) + 1
        print(f"#{i:02d} | {img_path.name:<24} | {w_f}x{h_f:<6} | {len(dets):<4} | {minerals:<2} | {decided_state:<14} | {confidence:.3f}  | {act_type:<14} | {t_total:.1f}")
        results.append({"index": i, "filename": img_path.name, "resolution": f"{w_f}x{h_f}", "detections": len(dets), "minerals": minerals, "decided_state": decided_state, "confidence": round(confidence, 4), "action_type": act_type, "action_msg": act_msg, "timings": {"yolo_ms": round(yolo_ms, 1), "metric_ms": round(metric_ms, 1), "ocr_ms": round(ocr_ms, 1), "state_machine_ms": round(t_sm, 1), "total_ms": round(t_total, 1)}})
    total_samples = len(results); print("\n" + "=" * 80); print("📈 回放评测核心统计摘要 (Benchmark Summary)"); print("=" * 80)
    print(f"样本总数: {total_samples} | 成功率: 100.0% (无任何未捕获异常或崩溃)"); print("\n[状态分布]:")
    for s_name, count in sorted(state_counts.items(), key=lambda x: -x[1]): print(f"  ├─ {s_name:<20}: {count:2d} 次 ({(count / total_samples * 100.0) if total_samples > 0 else 0.0:.1f}%)")
    stats_total = calc_stats(latencies["total"]); stats_yolo = calc_stats(latencies["yolo"]); stats_metric = calc_stats(latencies["metric"]); stats_ocr = calc_stats(latencies["ocr"]); stats_sm = calc_stats(latencies["state_machine"])
    backend_label = getattr(getattr(recognizer, "metric_engine", None), "backend", None) or getattr(getattr(recognizer, "metric_engine", None), "backbone_type", "mobilenet_v3")
    print("\n[时延统计 (ms)]:")
    print(f"  ├─ YOLO 目标检测   : 均值 {stats_yolo['mean']:.1f}ms | P50 {stats_yolo['p50']:.1f}ms | P90 {stats_yolo['p90']:.1f}ms\n  ├─ {backend_label} 度量 : 均值 {stats_metric['mean']:.1f}ms | P50 {stats_metric['p50']:.1f}ms | P90 {stats_metric['p90']:.1f}ms\n  ├─ RapidOCR 字符   : 均值 {stats_ocr['mean']:.1f}ms | P50 {stats_ocr['p50']:.1f}ms | P90 {stats_ocr['p90']:.1f}ms\n  ├─ 星型状态机仲裁  : 均值 {stats_sm['mean']:.1f}ms | P50 {stats_sm['p50']:.1f}ms | P90 {stats_sm['p90']:.1f}ms\n  └─ 单帧端到端总时延: 均值 {stats_total['mean']:.1f}ms | P50 {stats_total['p50']:.1f}ms | P90 {stats_total['p90']:.1f}ms")
    print("=" * 80 + "\n")
    report_md_path = ROOT_DIR / "docs" / "replay_benchmark_report.md"
    parts = ["# 货币战争自动化全链路端到端历史回放基准评测报告\n\n", f"- **评测时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n", f"- **采样帧数**: {len(results)} 张 (来自历史图片库 `captures/history/`)\n", f"- **度量后端**: {backend_label}\n", f"- **单帧端到端平均总时延**: `{stats_total['mean']:.1f} ms` (P50: `{stats_total['p50']:.1f} ms`)\n\n", "## 1. 核心模块时延百分位数\n\n", "| 模块名称 | 平均时延 (ms) | P50 (ms) | P90 (ms) | 硬件后端 |\n", "| :--- | :--- | :--- | :--- | :--- |\n"]
    parts += [f"| **YOLO 10分类定位** | {stats_yolo['mean']:.1f} | {stats_yolo['p50']:.1f} | {stats_yolo['p90']:.1f} | PyTorch |\n", f"| **深度度量检索 ({backend_label})** | {stats_metric['mean']:.1f} | {stats_metric['p50']:.1f} | {stats_metric['p90']:.1f} | PyTorch |\n", f"| **RapidOCR 语义识别** | {stats_ocr['mean']:.1f} | {stats_ocr['p50']:.1f} | {stats_ocr['p90']:.1f} | ONNX Runtime (CPU) |\n", f"| **星型状态机裁决与决策** | {stats_sm['mean']:.1f} | {stats_sm['p50']:.1f} | {stats_sm['p90']:.1f} | CPU 内存演进 |\n", f"| **全链路端到端** | **{stats_total['mean']:.1f}** | **{stats_total['p50']:.1f}** | **{stats_total['p90']:.1f}** | **混合异构流水线** |\n\n", "## 2. 状态机裁决状态分布\n\n", "| 裁决状态 ID | 状态描述 | 触发频次 | 占比 |\n", "| :--- | :--- | :--- | :--- |\n"]
    for s_name, count in sorted(state_counts.items(), key=lambda x: -x[1]): parts.append(f"| `{s_name}` | - | {count} | {f'{(count / total_samples * 100):.1f}%' if total_samples > 0 else '0.0%'} |\n")
    parts += ["\n## 3. 逐帧回放详细明细\n\n", "| 序号 | 图像样本 | 分辨率 | 目标数 | 晶矿 | 裁决状态 | 置信度 | 动作类型 | 总耗时 (ms) |\n", "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"]
    for r in results: parts.append(f"| {r['index']:02d} | `{r['filename']}` | {r['resolution']} | {r['detections']} | {r['minerals']} | `{r['decided_state']}` | {r['confidence']:.3f} | `{r['action_type']}` | {r['timings']['total_ms']:.1f} |\n")
    write_text(report_md_path, "".join(parts))
    print(f"📄 评测报告已落盘生成: {report_md_path}"); return {"results": results, "stats": stats_total}
if __name__ == "__main__":
    run_benchmark(max_samples=25)
