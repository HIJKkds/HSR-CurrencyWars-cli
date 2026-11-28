# -*- coding: utf-8 -*-
"""
tools/capture_interval.py - 轻量级定时截取游戏窗口原图工具（默认每 3 秒一帧）

复用 core.infra.capture.get_shared_capture() (WGC 遮挡免疫捕获)，零推理开销。
用法：
  python tools/capture_interval.py --interval 3.0
停止方式：
  Ctrl+C，或在输出目录创建 stop.flag 文件。
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.infra.capture import get_shared_capture


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="定时截取《崩坏：星穹铁道》游戏画面")
    parser.add_argument("--interval", type=float, default=3.0, help="截图间隔秒数（默认 3.0）")
    parser.add_argument("--out-dir", type=str, default="", help="保存目录（默认 captures/interval_YYYYMMDD_HHMMSS）")
    parser.add_argument("--ext", type=str, default=".png", choices=[".png", ".jpg"], help="图片格式")
    parser.add_argument("--max-shots", type=int, default=0, help="最大截帧数（0 为不限）")
    args = parser.parse_args()

    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "captures" / f"interval_{ts_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = out_dir / "stop.flag"
    pid_file = out_dir / "capture.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    cap = get_shared_capture()
    if not cap.start():
        print("[ERROR] 未找到《崩坏：星穹铁道》游戏窗口，无法启动捕获。", flush=True)
        return 1

    print(f"[START] out_dir={out_dir} interval={args.interval}s pid={os.getpid()}", flush=True)

    count = 0
    interval = max(0.5, float(args.interval))
    next_tick = time.perf_counter()

    try:
        while True:
            if stop_flag.exists():
                print(f"[STOP] 检测到停止信号，共保存 {count} 张截图。", flush=True)
                break

            now = time.perf_counter()
            if now < next_tick:
                time.sleep(min(0.2, next_tick - now))
                continue

            next_tick = now + interval
            f = cap.capture_single_frame(timeout=2.0)
            if f is None or not isinstance(f, np.ndarray) or f.size == 0:
                print("[WARN] 本次未取到有效帧，等待下一次...", flush=True)
                continue

            count += 1
            now_str = datetime.datetime.now().strftime("%H%M%S")
            fname = out_dir / f"shot_{count:04d}_{now_str}{args.ext}"
            if imwrite_unicode(fname, f):
                h, w = f.shape[:2]
                print(f"[SHOT {count:04d}] {fname.name} ({w}x{h})", flush=True)
            else:
                print(f"[WARN] 保存失败: {fname}", flush=True)

            if args.max_shots > 0 and count >= args.max_shots:
                print(f"[DONE] 已达最大截帧数 {args.max_shots}。", flush=True)
                break
    except KeyboardInterrupt:
        print(f"[STOP] 收到中断信号，共保存 {count} 张截图。", flush=True)
    finally:
        try:
            cap.stop()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
