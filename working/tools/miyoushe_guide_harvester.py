#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/miyoushe_guide_harvester.py - 米游社星穹铁道货币战争攻略采集与离线导入工具

设计原则：
1. 礼貌限流采集公开搜索接口（`bbs-api.miyoushe.com/post/wapi/searchPosts`, `gids=6`），
   强制请求间隔 `>= 1.0s`，使用规范请求头，严禁任何 CAPTCHA 绕过或鉴权规避；
   遇到 HTTP 403/429、风控提示或网络异常时立即优雅中止并保留已获取内容。
2. 支持 `--import-file <json_or_txt_path>` 离线批量导入（支持 JSON / JSONL / `---` 分隔纯文本或 Markdown），
   供本地人工整理与自动化单测使用，全程零联网依赖。
3. 原始贴归档至 `data/ml/raw_guides/`，经 `GuideParser` 解析去重后输出至 `data/ml/curated_lineups.jsonl`。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests

from core.ml.guide_parser import GuideParser
from core.ml.schema import (
    GuideLineupRecord,
    load_lineup_records_jsonl,
    save_lineup_records_jsonl,
)

logger = logging.getLogger("MiyousheGuideHarvester")

MIYOUSHE_SEARCH_POSTS_API = "https://bbs-api.miyoushe.com/post/wapi/searchPosts"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "ml" / "raw_guides"
DEFAULT_CURATED_PATH = PROJECT_ROOT / "data" / "ml" / "curated_lineups.jsonl"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_MD_SPLIT_RE = re.compile(r"(?m)^\s*---+\s*$")


def parse_markdown_guide_dump(raw_text: str, *, source: str = "offline_txt") -> List[Dict[str, Any]]:
    """将 `---` 分隔的纯文本或 Markdown 攻略集合拆分为标准帖子字典列表。"""
    chunks = [chunk.strip() for chunk in _MD_SPLIT_RE.split(str(raw_text or "")) if chunk.strip()]
    posts: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        lines = [ln.rstrip() for ln in chunk.splitlines()]
        non_empty = [ln for ln in lines if ln.strip()]
        if not non_empty:
            continue
        first_line = re.sub(r"^#+\s*", "", non_empty[0].strip()).strip()
        rest_lines = non_empty[1:] if len(non_empty) > 1 else []
        body = "\n".join(rest_lines).strip()
        digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:12]
        posts.append(
            {
                "post_id": f"offline_{idx}_{digest}",
                "title": first_line,
                "text": body or first_line,
                "source": source,
            }
        )
    return posts


def load_offline_posts(import_path: Path) -> List[Dict[str, Any]]:
    """从 `.json`、`.jsonl`、`.txt` 或 `.md` 文件读取原始帖子列表。"""
    p = Path(import_path)
    if not p.is_file():
        raise FileNotFoundError(f"离线导入文件不存在: {p}")

    raw_text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    if suffix == ".jsonl":
        posts: List[Dict[str, Any]] = []
        for line in raw_text.splitlines():
            clean = line.strip()
            if not clean:
                continue
            obj = json.loads(clean)
            if isinstance(obj, dict):
                posts.append(obj)
        return posts

    if suffix == ".json":
        payload = json.loads(raw_text)
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        if isinstance(payload, dict):
            if isinstance(payload.get("posts"), list):
                return [x for x in payload["posts"] if isinstance(x, dict)]
            if isinstance(payload.get("list"), list):
                return [x for x in payload["list"] if isinstance(x, dict)]
            data_sec = payload.get("data")
            if isinstance(data_sec, dict) and isinstance(data_sec.get("list"), list):
                return [x for x in data_sec["list"] if isinstance(x, dict)]
            return [payload]
        return []

    return parse_markdown_guide_dump(raw_text)


def _normalize_search_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    """兼容米游社 searchPosts 单条结构（含 post / stat / user 嵌套字段）与扁平结构。"""
    post_obj = item.get("post") if isinstance(item.get("post"), Mapping) else item
    stat_obj = item.get("stat") if isinstance(item.get("stat"), Mapping) else {}
    post_id = str(post_obj.get("post_id") or item.get("post_id") or "").strip()
    title = str(post_obj.get("subject") or post_obj.get("title") or item.get("title") or "").strip()
    content = post_obj.get("content") or post_obj.get("describe") or item.get("text") or ""
    created_at = post_obj.get("created_at") or item.get("created_at") or ""
    likes = stat_obj.get("like_num", item.get("likes", 0))
    bookmarks = stat_obj.get("bookmark_num", stat_obj.get("collect_num", item.get("bookmarks", 0)))

    return {
        "post_id": post_id,
        "title": title,
        "text": content,
        "source": str(item.get("source") or "miyoushe"),
        "likes": likes,
        "bookmarks": bookmarks,
        "created_at": created_at,
        "raw_url": (
            str(item.get("raw_url") or "")
            or (f"https://www.miyoushe.com/sr/article/{post_id}" if post_id else "")
        ),
    }


class MiyousheGuideHarvester:
    """米游社公开帖子采集与离线攻略整理器。"""

    def __init__(
        self,
        *,
        guide_parser: Optional[GuideParser] = None,
        raw_dir: Optional[Path] = None,
        curated_path: Optional[Path] = None,
        request_delay_s: float = 1.2,
        timeout_s: float = 15.0,
    ) -> None:
        self.parser = guide_parser or GuideParser()
        self.raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
        self.curated_path = Path(curated_path) if curated_path is not None else DEFAULT_CURATED_PATH
        self.request_delay_s = max(1.0, float(request_delay_s))
        self.timeout_s = float(timeout_s)

    @staticmethod
    def _default_headers() -> Dict[str, str]:
        return {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Referer": "https://www.miyoushe.com/",
        }

    def fetch_public_posts(
        self,
        keyword: str,
        *,
        max_pages: int = 3,
        page_size: int = 20,
        gids: int = 6,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """礼貌采集米游社公开搜索接口；遇到 403/429/风控或异常时优雅停止并返回已采结果。"""
        collected: List[Dict[str, Any]] = []
        aborted = False
        last_id = ""
        headers = self._default_headers()

        for page_idx in range(max(1, int(max_pages))):
            if page_idx > 0:
                time.sleep(self.request_delay_s)

            params: Dict[str, Any] = {
                "gids": int(gids),
                "keyword": str(keyword),
                "size": max(1, min(50, int(page_size))),
            }
            if last_id:
                params["last_id"] = last_id

            try:
                resp = requests.get(
                    MIYOUSHE_SEARCH_POSTS_API,
                    params=params,
                    headers=headers,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as exc:
                logger.warning("米游社公开接口请求异常，已优雅停止: %s", exc)
                aborted = True
                break

            if resp.status_code in (403, 429) or resp.status_code >= 400:
                logger.warning(
                    "米游社公开接口返回 HTTP %s，尊重限流/访问策略停止采集",
                    resp.status_code,
                )
                aborted = True
                break

            try:
                payload = resp.json()
            except ValueError as exc:
                logger.warning("米游社响应非 JSON，停止采集: %s", exc)
                aborted = True
                break

            retcode = payload.get("retcode", -1)
            if retcode != 0:
                logger.warning(
                    "米游社接口返回非零状态 retcode=%s message=%s，停止采集",
                    retcode,
                    payload.get("message", ""),
                )
                aborted = True
                break

            data = payload.get("data") or {}
            raw_items = data.get("posts") or data.get("list") or []
            if not isinstance(raw_items, list) or not raw_items:
                break

            for item in raw_items:
                if isinstance(item, Mapping):
                    collected.append(_normalize_search_item(item))

            is_last = bool(data.get("is_last", False))
            next_last_id = str(data.get("last_id") or "").strip()
            if is_last or not next_last_id:
                break
            last_id = next_last_id

        return collected, aborted

    def save_raw_posts(self, posts: Sequence[Mapping[str, Any]], tag: str = "posts") -> Optional[Path]:
        if not posts:
            return None
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(tag or "posts")).strip("_") or "posts"
        out_file = self.raw_dir / f"{safe_tag}_{stamp}.json"
        counter = 1
        while out_file.exists():
            out_file = self.raw_dir / f"{safe_tag}_{stamp}_{counter}.json"
            counter += 1
        out_file.write_text(json.dumps(list(posts), ensure_ascii=False, indent=2), encoding="utf-8")
        return out_file

    def curate_posts(
        self,
        raw_posts: Sequence[Mapping[str, Any]],
        *,
        tag: str = "import",
        merge_existing: bool = True,
    ) -> Dict[str, Any]:
        """保存原始贴并用 GuideParser 解析去重，合并写入 curated_lineups.jsonl。"""
        raw_file = self.save_raw_posts(raw_posts, tag=tag)
        parsed_records = self.parser.parse_batch(raw_posts)

        merged: List[GuideLineupRecord] = []
        if merge_existing and self.curated_path.is_file():
            merged.extend(load_lineup_records_jsonl(self.curated_path))
        merged.extend(parsed_records)

        # 基于 post_id 与角色集合指纹再次全局去重（保留 quality_weight 较高者）
        deduped: List[GuideLineupRecord] = []
        by_pid: Dict[str, int] = {}
        by_fp: Dict[frozenset[str], int] = {}
        for rec in merged:
            fp = frozenset(rec.roles)
            dup_idx: Optional[int] = None
            if rec.post_id and rec.post_id in by_pid:
                dup_idx = by_pid[rec.post_id]
            elif fp in by_fp:
                dup_idx = by_fp[fp]
            if dup_idx is not None:
                if rec.quality_weight > deduped[dup_idx].quality_weight:
                    deduped[dup_idx] = rec
                    if rec.post_id:
                        by_pid[rec.post_id] = dup_idx
                    by_fp[fp] = dup_idx
                continue
            idx = len(deduped)
            deduped.append(rec)
            if rec.post_id:
                by_pid[rec.post_id] = idx
            by_fp[fp] = idx

        save_lineup_records_jsonl(deduped, self.curated_path)
        return {
            "raw_count": len(raw_posts),
            "parsed_count": len(parsed_records),
            "curated_total": len(deduped),
            "raw_file": str(raw_file) if raw_file else "",
            "curated_path": str(self.curated_path),
        }

    def import_offline_file(
        self,
        import_file: Path,
        *,
        merge_existing: bool = True,
    ) -> Dict[str, Any]:
        posts = load_offline_posts(import_file)
        return self.curate_posts(
            posts,
            tag=f"offline_{Path(import_file).stem}",
            merge_existing=merge_existing,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8")
                except Exception:
                    pass

    parser = argparse.ArgumentParser(
        description="米游社星穹铁道货币战争攻略采集与离线整理工具（严守限流与合规策略）"
    )
    parser.add_argument("--import-file", type=str, help="离线导入 JSON / JSONL / --- 分隔文本或 Markdown 文件路径")
    parser.add_argument("--keyword", type=str, default="货币战争 阵容", help="公开论坛搜索关键词")
    parser.add_argument("--max-pages", type=int, default=2, help="最大抓取页数（默认 2）")
    parser.add_argument("--page-size", type=int, default=20, help="每页拉取条数（默认 20）")
    parser.add_argument("--delay", type=float, default=1.2, help="请求间隔秒数（强制 >= 1.0s）")
    parser.add_argument("--raw-dir", type=str, default=str(DEFAULT_RAW_DIR), help="原始帖归档目录")
    parser.add_argument("--output", type=str, default=str(DEFAULT_CURATED_PATH), help="解析后 JSONL 输出路径")
    parser.add_argument("--no-merge", action="store_true", help="覆盖输出文件而不与已有 curated_lineups.jsonl 合并")
    args = parser.parse_args(argv)

    harvester = MiyousheGuideHarvester(
        raw_dir=Path(args.raw_dir),
        curated_path=Path(args.output),
        request_delay_s=args.delay,
    )

    if args.import_file:
        summary = harvester.import_offline_file(
            Path(args.import_file),
            merge_existing=not args.no_merge,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    raw_posts, aborted = harvester.fetch_public_posts(
        keyword=args.keyword,
        max_pages=args.max_pages,
        page_size=args.page_size,
    )
    summary = harvester.curate_posts(
        raw_posts,
        tag="miyoushe_search",
        merge_existing=not args.no_merge,
    )
    summary["aborted"] = aborted
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
