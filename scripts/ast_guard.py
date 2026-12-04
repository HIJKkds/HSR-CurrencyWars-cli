#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compact AST guard: Layer-2 zero-tolerance, Chinese-literal ratchet, and hardcoded prod-path guard."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "config" / "ast_guard_baseline.json"
CORE_ROOT = REPO_ROOT / "autochess" / "core"
SCAN_PACKAGES = ("decision", "state_machine", "season")
LAYER2_SENTINELS = frozenset(("空", "前排", "后排", "前后排", "未知角色", "新购角色"))
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ABS_PATH_RE = re.compile(r"""(?:[A-Za-z]:\\(?:Users|StarRailAutoChess|work|code)[^\s'"`]*|(?<![.\w/])/(?:Users|home)/[^\s'"`]+)""", re.I)
EXEMPT_PATH_RE = re.compile(r"C:\\Windows(?:\\Fonts)?", re.I)
PROD_EXTS = {".py", ".js", ".ts", ".tsx", ".rs"}
SKIP_DIRS = {".git", ".venv", "node_modules", "target", "__pycache__", "tests", "docs", "dist", "captures", "logs", "my_dataset", "my_dataset_v15", "my_dataset_v16_retrain"}


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def _scan_cjk_literals(path: Path) -> List[Tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    docs = _docstring_ids(tree)
    hits: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            if CJK_RE.search(node.value):
                hits.append((getattr(node, "lineno", 0), node.value))
    return hits


def _iter_core_files() -> Iterator[Tuple[str, Path]]:
    for pkg in SCAN_PACKAGES:
        root = CORE_ROOT / pkg
        if root.exists():
            for p in sorted(root.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    yield p.relative_to(CORE_ROOT).as_posix(), p


def _is_layer2(rel: str) -> bool:
    return rel.startswith("decision/mechanics/") or rel == "state_machine/flows.py"


def check_cjk(update: bool = False) -> int:
    counts: Dict[str, int] = {}
    l2_violations: List[str] = []
    for rel, path in _iter_core_files():
        try:
            hits = _scan_cjk_literals(path)
        except SyntaxError as exc:
            print(f"[SYNTAX] {rel}: {exc}", file=sys.stderr)
            return 2
        if _is_layer2(rel):
            for lineno, val in hits:
                if val.strip() not in LAYER2_SENTINELS:
                    l2_violations.append(f"{rel}:{lineno}: {val!r}")
        else:
            counts[rel] = len(hits)

    if update:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(), "scan_root": "autochess/core", "packages": list(SCAN_PACKAGES), "counts": dict(sorted(counts.items()))}
        BASELINE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Updated baseline ({len(counts)} files, total={sum(counts.values())})")
        return 0 if not l2_violations else 1

    rc = 0
    if l2_violations:
        print(f"[FAIL] Layer-2 CJK violations ({len(l2_violations)}):")
        for v in l2_violations[:25]:
            print(f"  {v}")
        rc = 1

    raw_bl = json.loads(BASELINE_PATH.read_text(encoding="utf-8")) if BASELINE_PATH.exists() else {}
    baseline = raw_bl.get("counts", raw_bl.get("files", {}))
    for rel, count in sorted(counts.items()):
        limit = baseline.get(rel, 0)
        if count > limit:
            print(f"[FAIL] {rel}: CJK literals {count} > baseline {limit}")
            rc = 1
    if rc == 0:
        print(f"[OK] AST CJK guard passed ({len(counts)} files checked)")
    return rc


def check_prod_paths() -> int:
    violations: List[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in PROD_EXTS or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name in {"ast_guard.py", "install_dsh_plugin.mjs"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if p.suffix == ".rs" and "#[cfg(test)]" in line:
                break
            if line.lstrip().startswith(("#", "//", "*")):
                continue
            for m in ABS_PATH_RE.finditer(line):
                if not EXEMPT_PATH_RE.search(m.group(0)):
                    violations.append(f"{p.relative_to(REPO_ROOT).as_posix()}:{lineno}: {m.group(0)}")
    if violations:
        print(f"[FAIL] Hardcoded absolute paths ({len(violations)}):")
        for v in violations[:25]:
            print(f"  {v}")
        return 1
    print("[OK] Prod path guard passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="StarRailAutoChess compact AST guard")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-prod-paths", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args()
    rc = 0
    if args.update_baseline:
        rc = max(rc, check_cjk(update=True))
    elif args.check or not args.check_prod_paths:
        rc = max(rc, check_cjk(update=False))
    if args.check_prod_paths:
        rc = max(rc, check_prod_paths())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
