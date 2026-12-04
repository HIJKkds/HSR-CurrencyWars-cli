# -*- coding: utf-8 -*-
"""轻量定时截取游戏窗口原图（默认 3s/帧），支持 stop.flag 优雅停止。"""
from __future__ import annotations
import argparse, datetime, os, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import imwrite_unicode
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
def main() -> int:
    parser = argparse.ArgumentParser(description="定时截取《崩坏：星穹铁道》游戏画面")
    parser.add_argument("--interval", type=float, default=3.0, help="截图间隔秒数（默认 3.0）")
    parser.add_argument("--out-dir", type=str, default="", help="保存目录（默认 captures/interval_YYYYMMDD_HHMMSS）")
    parser.add_argument("--ext", type=str, default=".png", choices=[".png", ".jpg"], help="图片格式")
    parser.add_argument("--max-shots", type=int, default=0, help="最大截帧数（0 为不限）")
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "captures" / f"interval_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True); stop_flag, pid_file = out_dir / "stop.flag", out_dir / "capture.pid"; pid_file.write_text(str(os.getpid()), encoding="utf-8")
    import numpy as np; from core.infra.capture import get_shared_capture; cap = get_shared_capture()
    if not cap.start(): print("[ERROR] 未找到《崩坏：星穹铁道》游戏窗口，无法启动捕获。", flush=True); return 1
    print(f"[START] out_dir={out_dir} interval={args.interval}s pid={os.getpid()}", flush=True); count, interval, next_tick = 0, max(0.5, float(args.interval)), time.perf_counter()
    try:
        while True:
            if stop_flag.exists(): print(f"[STOP] 检测到停止信号，共保存 {count} 张截图。", flush=True); break
            if (now := time.perf_counter()) < next_tick: time.sleep(min(0.2, next_tick - now)); continue
            next_tick = now + interval
            f = cap.capture_single_frame(timeout=2.0)
            if f is None or not isinstance(f, np.ndarray) or f.size == 0: print("[WARN] 本次未取到有效帧，等待下一次...", flush=True); continue
            count += 1
            fname = out_dir / f"shot_{count:04d}_{datetime.datetime.now().strftime('%H%M%S')}{args.ext}"
            if imwrite_unicode(fname, f): print(f"[SHOT {count:04d}] {fname.name} ({f.shape[1]}x{f.shape[0]})", flush=True)
            else: print(f"[WARN] 保存失败: {fname}", flush=True)
            if args.max_shots > 0 and count >= args.max_shots: print(f"[DONE] 已达最大截帧数 {args.max_shots}。", flush=True); break
    except KeyboardInterrupt: print(f"[STOP] 收到中断信号，共保存 {count} 张截图。", flush=True)
    finally:
        try: cap.stop()
        except Exception: pass
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
