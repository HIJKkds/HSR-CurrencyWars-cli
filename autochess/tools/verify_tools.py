# -*- coding: utf-8 -*-
"""autochess/tools 目录卫生校验：登记表自洽 / 无悬空 / 无未登记脚本 / 全部可编译 / 无私机绝对路径。"""
from __future__ import annotations
import argparse, ast, json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple
from tools._common import REPO_ROOT, TOOLS_DIR
REGISTRY_PATH = TOOLS_DIR / "_registry.yaml"; SELF_NAME = Path(__file__).name
SKIP_DIR_NAMES = frozenset({"__pycache__", ".mypy_cache", ".pytest_cache"})
SKIP_FILE_NAMES = frozenset({"__init__.py", SELF_NAME})
REQUIRED_FIELDS = ("name", "category", "purpose", "entry")
_HOME_DIR_NAMES = ("hom" + "e", "Us" + "ers")
_WIN_ABS_RE = re.compile(r"(?<![\w.])[A-Za-z]:[\\/][^\s'\"|<>*?\x00]{1,}")
_POSIX_HOME_RE = re.compile(r"(?<![\w.])/(?:" + "|".join(_HOME_DIR_NAMES) + r")/[^\s'\"|<>*?/]{1,}")
_OS_PATH_PREFIXES = ("c:" + "\\windows", "c:/windows", "c:" + "\\program files", "c:/program files", "c:" + "\\programdata", "c:/programdata")
class RegistryError(RuntimeError): """登记表格式错误（不是条目内容错误）。"""
def _scalar(value: str) -> str: value = value.strip(); return value[1:-1] if len(value) >= 2 and value[0] == value[-1] and value[0] in ("\"", "'") else value
def parse_registry(text: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {"categories": {}, "tools": []}
    section = current = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"): continue
        indent, body = len(raw) - len(raw.lstrip()), raw.strip()
        if indent == 0:
            name, sep, value = body.partition(":")
            if not sep: raise RegistryError("第 %d 行缺少冒号: %s" % (lineno, body))
            name, current = name.strip(), None
            if value.strip(): section, data[name] = None, _scalar(value)
            elif name not in ("categories", "tools"): raise RegistryError("第 %d 行出现未支持的顶层块: %s" % (lineno, name))
            else: section = name
            continue
        if section == "categories":
            if indent != 2: raise RegistryError("第 %d 行缩进错误（categories 项需 2 空格）" % lineno)
            key, sep, value = body.partition(":")
            if not sep: raise RegistryError("第 %d 行缺少冒号: %s" % (lineno, body))
            data["categories"][key.strip()] = _scalar(value)
            continue
        if section == "tools":
            if body.startswith("- "): current = {}; data["tools"].append(current); body = body[2:].strip()
            elif current is None: raise RegistryError("第 %d 行的字段出现在任何条目之前" % lineno)
            key, sep, value = body.partition(":")
            if not sep: raise RegistryError("第 %d 行缺少冒号: %s" % (lineno, body))
            current[key.strip()] = _scalar(value)
            continue
        raise RegistryError("第 %d 行不属于任何已识别块: %s" % (lineno, body))
    return data
def iter_py_files() -> Iterator[Path]:
    return (p for p in sorted(TOOLS_DIR.rglob("*.py")) if not any(part in SKIP_DIR_NAMES for part in p.parts) and p.name != "__init__.py")
def iter_tool_scripts() -> Iterator[Path]: return (p for p in iter_py_files() if p.name not in SKIP_FILE_NAMES)
def check_registry_entries(data: Dict[str, Any], errors: List[str]) -> List[Dict[str, str]]:
    categories = data.get("categories") or {}
    if not isinstance(categories, dict) or not categories: errors.append("登记表缺少 categories 声明"); categories = {}
    entries = data.get("tools") or []
    if not isinstance(entries, list) or not entries: errors.append("登记表缺少 tools 列表"); return []
    seen: Dict[str, int] = {}; valid: List[Dict[str, str]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict): errors.append("tools[%d] 不是映射" % idx); continue
        if missing := [f for f in REQUIRED_FIELDS if not str(entry.get(f) or "").strip()]: errors.append("tools[%d] 缺少字段: %s" % (idx, ",".join(missing))); continue
        name = str(entry["name"]).replace("\\", "/").strip("/")
        if name in seen: errors.append("tools[%d] 与 tools[%d] 重复登记: %s" % (idx, seen[name], name)); continue
        seen[name] = idx
        if name.startswith(("autochess/", "../", "/")): errors.append("tools[%d] name 必须是相对 tools/ 的路径: %s" % (idx, name)); continue
        if not (TOOLS_DIR / name).is_file(): errors.append("tools[%d] 悬空路径（文件不存在）: %s" % (idx, name)); continue
        category = str(entry["category"]).strip()
        if categories and category not in categories: errors.append("tools[%d] 未声明的 category: %s" % (idx, category)); continue
        entry_cmd = str(entry["entry"])
        if name not in entry_cmd: errors.append("tools[%d] entry 与 name 不一致: %s" % (idx, entry_cmd)); continue
        valid.append({k: str(entry[k]) for k in REQUIRED_FIELDS})
    return valid
def check_no_unregistered(registered: List[Dict[str, str]], errors: List[str]) -> None:
    known = {e["name"] for e in registered}
    [errors.append("未登记脚本（请补进 _registry.yaml）: %s" % p.relative_to(TOOLS_DIR).as_posix()) for p in iter_tool_scripts() if p.relative_to(TOOLS_DIR).as_posix() not in known]
def check_compiles(errors: List[str]) -> int:
    ok = 0
    for path in iter_py_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        try: source = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc: errors.append("读取失败 %s: %s" % (rel, exc)); continue
        try: ast.parse(source, filename=rel)
        except SyntaxError as exc: errors.append("语法错误 %s:%s: %s" % (rel, exc.lineno, exc.msg)); continue
        ok += 1
    return ok
def _iter_string_literals(tree: ast.AST) -> Iterator[Tuple[int, str]]:
    docs = {id(body[0].value) for node in ast.walk(tree) for body in [getattr(node, "body", [])] if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs: yield getattr(node, "lineno", 0), node.value
def _is_os_system_path(candidate: str) -> bool: lowered = candidate.lower().replace("/", "\\"); return any(lowered.startswith(p.replace("/", "\\")) or p.replace("/", "\\").startswith(lowered) for p in _OS_PATH_PREFIXES)
def check_no_private_paths(errors: List[str]) -> None:
    for path in iter_py_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        try: tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel)
        except (OSError, UnicodeDecodeError, SyntaxError): continue
        [errors.append("硬编码私机绝对路径 %s:%d: %s" % (rel, lineno, match.group(0))) for lineno, literal in _iter_string_literals(tree) for regex in (_WIN_ABS_RE, _POSIX_HOME_RE) for match in regex.finditer(literal) if not _is_os_system_path(match.group(0))]
def verify() -> Dict[str, Any]:
    errors: List[str] = []; registered: List[Dict[str, str]] = []; compiled = 0
    if not REGISTRY_PATH.is_file(): errors.append("缺少登记表: %s" % REGISTRY_PATH.relative_to(REPO_ROOT).as_posix())
    else:
        try: data = parse_registry(REGISTRY_PATH.read_text(encoding="utf-8-sig"))
        except RegistryError as exc: errors.append("登记表格式错误: %s" % exc); data = {}
        if data:
            registered = check_registry_entries(data, errors); check_no_unregistered(registered, errors)
            compiled = check_compiles(errors); check_no_private_paths(errors)
    return {"ok": not errors, "registry": REGISTRY_PATH.relative_to(REPO_ROOT).as_posix(), "registered": len(registered), "compiled": compiled, "errors": errors}
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="autochess/tools 目录卫生校验（纯标准库）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--quiet", action="store_true", help="只输出最终 PASS/FAIL 结论行")
    args = parser.parse_args(argv)
    report = verify()
    if args.json: print(json.dumps(report, ensure_ascii=False, indent=2)); return 0 if report["ok"] else 1
    if not args.quiet:
        print("[verify_tools] registry=%s registered=%d compiled=%d" % (report["registry"], report["registered"], report["compiled"]))
        [print("[verify_tools] FAIL - %s" % err) for err in report["errors"]]
    if report["ok"]: print("[verify_tools] PASS - 登记表双向一致 / 全部可编译 / 无硬编码私机路径"); return 0
    print("[verify_tools] FAIL - %d 项违规（详见上方）" % len(report["errors"]))
    return 1
if __name__ == "__main__":
    sys.exit(main())
