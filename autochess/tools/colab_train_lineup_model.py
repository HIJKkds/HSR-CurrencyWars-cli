# -*- coding: utf-8 -*-
"""通过 Google Colab CLI 调用云端 CUDA GPU 训练阵容排序模型。"""
from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import ensure_paths, get_logger, load_json, save_json
ensure_paths(); import argparse, os, shutil, subprocess, tempfile, time, zipfile
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]; DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"; DEFAULT_MODEL_OUT = PROJECT_ROOT / "data" / "ml" / "models" / "lineup_ranker.onnx"; DEFAULT_META_OUT = PROJECT_ROOT / "data" / "ml" / "models" / "lineup_ranker.meta.json"
def resolve_colab_binary(explicit_path=None):
    if explicit_path and pathlib.Path(explicit_path).is_file(): return str(pathlib.Path(explicit_path))
    found = shutil.which("colab") or shutil.which("colab.exe") or shutil.which("colab.EXE"); candidate = pathlib.Path.home() / ".local" / "bin" / "colab.EXE"
    if found or candidate.is_file(): return found or str(candidate)
    raise FileNotFoundError("未找到 colab CLI，请确认已安装 google-colab-cli 并加入 PATH")
def _run_colab(colab_bin, args, timeout=300):
    env = os.environ.copy(); env["PYTHONIOENCODING"] = "utf-8"; env["PYTHONUTF8"] = "1"; env["COLUMNS"] = "140"
    cmd = [colab_bin] + args; print(f"[Colab] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout)
    print(proc.stdout.strip(), flush=True) if proc.stdout.strip() else None; print("[Colab STDERR]", proc.stderr.strip(), flush=True) if proc.stderr.strip() else None; return proc
def build_training_bundle(zip_path, data_path):
    stubs = {"core/__init__.py": "# Headless Linux Colab training package stub\n", "core/infra/__init__.py": "# Headless Linux Colab training package stub\n", "core/infra/elevation.py": "def is_admin(): return False\ndef request_elevation(*a, **kw): return False\ndef ensure_system_context(*a, **kw): return None\n", "core/infra/high_performance_capture.py": "class GeometryCache:\n    def __init__(self, *a, **kw): pass\n", "core/infra/geometry.py": "class UILayoutAnchors:\n    SELL_ZONE = (0.5, 0.92)\n    def __getattr__(self, name): return (0.5, 0.5)\ndef get_anchor_pos(*a, **kw): return (960, 540)\n",
             "core/decision/__init__.py": "# Headless Linux Colab training package stub\n", "core/decision/rules/__init__.py": "# Headless Linux Colab training package stub\n", "core/decision/mechanics/__init__.py": "# Headless Linux Colab training package stub\n", "core/season/__init__.py": "# Headless Linux Colab training package stub\n"}
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in (PROJECT_ROOT / "core").rglob("*.py"):
            if "__pycache__" in py_file.parts: continue
            rel = py_file.relative_to(PROJECT_ROOT).as_posix(); zf.writestr(rel, stubs[rel]) if rel in stubs else zf.write(py_file, rel); count += 1
        for data_file in (PROJECT_ROOT / "data").rglob("*"):
            rel_parts = data_file.relative_to(PROJECT_ROOT / "data").parts
            if not data_file.is_file() or data_file.suffix.lower() not in (".json", ".yaml", ".yml"): continue
            if rel_parts and rel_parts[0] == "ml" and len(rel_parts) >= 2 and rel_parts[1] in ("raw_official", "models"): continue
            zf.write(data_file, data_file.relative_to(PROJECT_ROOT).as_posix()); count += 1
        seasons_dir = PROJECT_ROOT / "assets" / "seasons"
        for cfg_file in (seasons_dir.rglob("*") if seasons_dir.is_dir() else []):
            if cfg_file.is_file() and cfg_file.suffix.lower() in (".json", ".yaml", ".yml"): zf.write(cfg_file, cfg_file.relative_to(PROJECT_ROOT).as_posix()); count += 1
        if not data_path.is_file(): raise FileNotFoundError(f"训练数据文件不存在: {data_path}")
        zf.write(data_path, "data/ml/official_curated_lineups.jsonl"); count += 1
    return count
def main(argv=None):
    parser = argparse.ArgumentParser(description="使用 Google Colab CUDA GPU 训练并回传阵容排序 ONNX 模型")
    parser.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100", "G4", "H100"], help="Colab GPU 型号"); parser.add_argument("--session", type=str, default=f"cw-lineup-{int(time.time()) % 100000}", help="Colab 会话名")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_PATH), help="官方攻略 JSONL 路径"); parser.add_argument("--model-out", type=str, default=str(DEFAULT_MODEL_OUT), help="本地 ONNX 输出路径")
    parser.add_argument("--meta-out", type=str, default=str(DEFAULT_META_OUT), help="本地元数据输出路径"); parser.add_argument("--epochs", type=int, default=120, help="训练轮数")
    parser.add_argument("--hidden-dim", type=int, default=160, help="Residual-MLP 隐藏维度"); parser.add_argument("--num-blocks", type=int, default=3, help="Pre-LN Residual Block 层数")
    parser.add_argument("--dropout", type=float, default=0.22, help="Residual-MLP Dropout 比例"); parser.add_argument("--weight-decay", type=float, default=3e-3, help="AdamW 权重衰减")
    parser.add_argument("--samples-per-stage", type=int, default=16, help="每阶段采样切片数"); parser.add_argument("--negatives-per-group", type=int, default=7, help="每组困难负样本数")
    parser.add_argument("--keep-session", action="store_true", help="训练后保留 Colab 会话不自动 stop"); parser.add_argument("--colab-bin", type=str, default="", help="显式指定 colab 可执行文件路径")
    args = parser.parse_args(argv); colab_bin = resolve_colab_binary(args.colab_bin or None)
    data_path, model_out, meta_out = pathlib.Path(args.data), pathlib.Path(args.model_out), pathlib.Path(args.meta_out); model_out.parent.mkdir(parents=True, exist_ok=True); meta_out.parent.mkdir(parents=True, exist_ok=True); session_created = False
    with tempfile.TemporaryDirectory(prefix="cw_colab_") as td:
        td_path = pathlib.Path(td); bundle_zip = td_path / "lineup_bundle.zip"; n_files = build_training_bundle(bundle_zip, data_path); size_kb = bundle_zip.stat().st_size / 1024.0
        print(f"[Pack] 已打包 {n_files} 个文件 -> {bundle_zip.name} ({size_kb:.1f} KB)", flush=True)
        remote_runner = td_path / "remote_train.py"
        remote_runner.write_text("\n".join([
            'import os, sys, zipfile, subprocess, json, torch\nprint("=== Colab GPU Diagnostics ===", flush=True)\nprint("CUDA available:", torch.cuda.is_available(), flush=True)',
            'if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0), flush=True)\nworkdir = "/content/cw_train"; os.makedirs(workdir, exist_ok=True); zf = zipfile.ZipFile("/content/lineup_bundle.zip"); zf.extractall(workdir); zf.close(); need = []',
            'for mod, pkg in (("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("yaml", "pyyaml")):\n    try: __import__(mod)\n    except ImportError: need.append(pkg)',
            'if need:\n    print("Installing missing packages:", need, flush=True)\n    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + need)',
            'os.chdir(workdir); os.environ["SR_PROJECT_ROOT"] = workdir; os.environ["SR_DATA_DIR"] = os.path.join(workdir, "data")\nif workdir not in sys.path: sys.path.insert(0, workdir)\nfrom core.ml import train_lineup_model',
            f'cli_args = ["--data", "/content/cw_train/data/ml/official_curated_lineups.jsonl", "--model-out", "/content/lineup_ranker.onnx", "--meta-out", "/content/lineup_ranker.meta.json", "--epochs", "{int(args.epochs)}", "--hidden-dim", "{int(args.hidden_dim)}", "--num-blocks", "{int(args.num_blocks)}", "--dropout", "{float(args.dropout)}", "--weight-decay", "{float(args.weight_decay)}", "--samples-per-stage", "{int(args.samples_per_stage)}", "--negatives-per-group", "{int(args.negatives_per_group)}"]',
            'print("Running in-process train_lineup_model.main:", " ".join(cli_args), flush=True); rc = train_lineup_model.main(cli_args)\nif rc != 0: raise RuntimeError(f"train_lineup_model.main failed with exit code {rc}")',
            'meta = json.loads(open("/content/lineup_ranker.meta.json", encoding="utf-8").read()); meta["trained_on"] = "google_colab_cuda"; meta["colab_gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"\nwith open("/content/lineup_ranker.meta.json", "w", encoding="utf-8") as f: json.dump(meta, f, ensure_ascii=False, indent=2)\nprint("=== Colab Training Finished ===", flush=True); print(json.dumps({"colab_gpu": meta["colab_gpu"], "param_count": meta["param_count"], "val_metrics": meta["val_metrics"], "onnx_max_abs_diff": meta["onnx_max_abs_diff"]}, ensure_ascii=False, indent=2), flush=True)',
        ]) + "\n", encoding="utf-8")
        try:
            r_new = _run_colab(colab_bin, ["new", "--session", args.session, "--gpu", args.gpu], timeout=240)
            if r_new.returncode != 0: print(f"[Error] 申请 Colab {args.gpu} 会话失败 (rc={r_new.returncode})", flush=True); return r_new.returncode
            session_created = True; ok_up = False
            for attempt in range(1, 4):
                if _run_colab(colab_bin, ["upload", "--session", args.session, str(bundle_zip), "/content/lineup_bundle.zip"], timeout=120).returncode == 0: ok_up = True; break
                time.sleep(2.0 * attempt)
            if not ok_up: return 1
            r_exec = _run_colab(colab_bin, ["exec", "--session", args.session, "--timeout", "300", "--file", str(remote_runner)], timeout=420)
            if r_exec.returncode != 0 or "=== Colab Training Finished ===" not in r_exec.stdout: print("[Error] 远程训练未正常完成，跳过下载。", flush=True); return 1
            def _dl(remote_p, local_p, retries=3):
                for attempt in range(1, retries + 1):
                    if (res := _run_colab(colab_bin, ["download", "--session", args.session, remote_p, str(local_p)], timeout=120)).returncode == 0 and local_p.is_file() and local_p.stat().st_size > 0: return True
                    time.sleep(1.5 * attempt)
                return False
            if not (_dl("/content/lineup_ranker.onnx", model_out) and _dl("/content/lineup_ranker.meta.json", meta_out)): return 1
            print(f"[Done] 已拉回 Colab CUDA 模型 -> {model_out} ({model_out.stat().st_size} bytes)", flush=True); print(f"[Done] 已拉回元数据 -> {meta_out}", flush=True)
            return 0
        finally:
            if session_created and not args.keep_session: print(f"[Cleanup] 释放 Colab 会话 {args.session} ...", flush=True); _run_colab(colab_bin, ["stop", "--session", args.session], timeout=60)
if __name__ == "__main__":
    raise SystemExit(main())
