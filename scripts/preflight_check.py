#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-click environment preflight diagnostics for HSR-CurrencyWars-cli.

Usage:
    python scripts/preflight_check.py
    python scripts/preflight_check.py --json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("numpy", "Core numerical arrays"),
    ("cv2", "OpenCV image processing"),
    ("yaml", "YAML configuration loader (PyYAML)"),
    ("fastapi", "Local unified API server"),
    ("pydantic", "API schema validation"),
    ("onnxruntime", "ONNX inference runtime (YOLO / ArcFace / OCR)"),
)

OPTIONAL_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("rapidocr_onnxruntime", "PP-OCRv4 HUD & card OCR"),
    ("torch", "Optional PyTorch / CUDA acceleration"),
    ("windows_capture", "Windows Graphics Capture (WGC) low-overhead grabber"),
    ("uvicorn", "ASGI server for local API"),
)

KEY_ASSETS: Tuple[Tuple[str, str], ...] = (
    ("contract/cw-bridge.v1.json", "Cross-language bridge contract"),
    ("autochess/data/knowledge/currency_wars_s2_kb.json", "Season 2 structured knowledge base"),
    ("autochess/data/ml/models/self_play_prior.json", "Distilled self-play prior"),
    ("autochess/data/ml/models/modal_synergy_prior.json", "Distilled modal synergy prior"),
    ("YOLO/runs/my_model/weights/best.onnx", "YOLOv11 15-class detection model"),
    ("YOLO/deep_metric/models/arcface_slot_classifier.onnx", "ArcFace slot recognition model"),
    ("YOLO/deep_metric/models/empty_slot_head.onnx", "Empty-slot classifier head"),
)


def _check_python() -> Dict[str, Any]:
    ver = sys.version_info
    ok = (ver.major, ver.minor) >= (3, 10)
    return {
        "name": "python",
        "status": "ok" if ok else "fail",
        "detail": f"{ver.major}.{ver.minor}.{ver.micro} ({sys.executable})",
        "hint": "" if ok else "Python 3.10+ (recommended 3.11.x) is required.",
    }


def _check_packages(pkgs: Tuple[Tuple[str, str], ...], *, required: bool) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for mod_name, desc in pkgs:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            results.append({"name": f"pkg:{mod_name}", "status": "ok", "detail": f"{ver} ({desc})", "hint": ""})
        except Exception as exc:
            results.append({
                "name": f"pkg:{mod_name}",
                "status": "fail" if required else "warn",
                "detail": f"missing ({desc}): {exc}",
                "hint": "Install via: pip install -r autochess/requirements.txt",
            })
    return results


def _check_ort_providers() -> Dict[str, Any]:
    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers() or [])
        ort_ver = str(getattr(ort, "__version__", "") or "")
        cuda_listed = "CUDAExecutionProvider" in providers
        cuda_usable = False
        if cuda_listed:
            try:
                sys.path.insert(0, str(REPO_ROOT / "autochess"))
                from core.infra.ort_providers import is_cuda_ort_usable  # type: ignore

                cuda_usable = bool(is_cuda_ort_usable())
            except Exception:
                cuda_usable = False
        dml_listed = "DmlExecutionProvider" in providers
        if cuda_listed and not cuda_usable:
            ort_major_minor = tuple(int(x) for x in ort_ver.split(".")[:2] if x.isdigit())
            need_cuda = "CUDA 13 (e.g. nvidia-cublas / CUDA 13 toolkit) or switch to onnxruntime-gpu<1.24 for CUDA 12" if ort_major_minor >= (1, 24) else "CUDA 12 runtime DLLs (cublasLt64_12.dll / cuDNN 9)"
            return {
                "name": "accelerator",
                "status": "warn",
                "detail": f"ONNXRuntime {ort_ver} lists CUDAExecutionProvider but runtime DLLs are missing (will fall back to {'DirectML' if dml_listed else 'CPU'})",
                "hint": f"To enable NVIDIA GPU acceleration, install matching {need_cuda}.",
            }
        has_gpu = cuda_usable or dml_listed or ("TensorrtExecutionProvider" in providers and cuda_usable)
        return {
            "name": "accelerator",
            "status": "ok" if has_gpu else "warn",
            "detail": f"ONNXRuntime {ort_ver} providers: {', '.join(providers) or 'none'}",
            "hint": "" if has_gpu else "Running on CPU only; install onnxruntime-gpu (NVIDIA) or onnxruntime-directml (AMD/Intel) for lower latency.",
        }
    except Exception:
        return {"name": "accelerator", "status": "warn", "detail": "onnxruntime unavailable", "hint": "Install onnxruntime-gpu or onnxruntime-directml."}


def _check_assets() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for rel, desc in KEY_ASSETS:
        p = REPO_ROOT / rel
        if p.is_file():
            size_kb = p.stat().st_size / 1024.0
            results.append({"name": f"asset:{rel}", "status": "ok", "detail": f"{size_kb:.1f} KB ({desc})", "hint": ""})
        else:
            is_weight = rel.startswith("YOLO/")
            results.append({
                "name": f"asset:{rel}",
                "status": "warn" if is_weight else "fail",
                "detail": f"not found ({desc})",
                "hint": "Download release weights or place model file at this path." if is_weight else "Repository file missing; run git status.",
            })
    return results


def _check_port(port: int = 18765) -> Dict[str, Any]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.35)
    try:
        in_use = s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()
    return {
        "name": f"port:{port}",
        "status": "ok",
        "detail": "listening (desktop backend appears online)" if in_use else "free (ready for desktop backend launch)",
        "hint": "",
    }


def run_preflight() -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = [_check_python()]
    checks.extend(_check_packages(REQUIRED_PACKAGES, required=True))
    checks.extend(_check_packages(OPTIONAL_PACKAGES, required=False))
    checks.append(_check_ort_providers())
    checks.extend(_check_assets())
    checks.append(_check_port(18765))

    fails = sum(1 for c in checks if c["status"] == "fail")
    warns = sum(1 for c in checks if c["status"] == "warn")
    return {
        "ok": fails == 0,
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "repo_root": str(REPO_ROOT),
        "summary": {"total": len(checks), "ok": len(checks) - fails - warns, "warn": warns, "fail": fails},
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight environment diagnostics for HSR-CurrencyWars-cli")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    report = run_preflight()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"HSR-CurrencyWars-cli Preflight Check  [{report['platform']}]")
        print(f"Repo: {report['repo_root']}\n")
        icons = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
        for item in report["checks"]:
            print(f"  {icons[item['status']]} {item['name']:44s} {item['detail']}")
            if item["hint"]:
                print(f"         -> {item['hint']}")
        s = report["summary"]
        print(f"\nSummary: {s['ok']} ok, {s['warn']} warn, {s['fail']} fail (ready={report['ok']})")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
