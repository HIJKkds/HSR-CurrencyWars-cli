# -*- coding: utf-8 -*-
"""
core/perception/html_reporter.py - 单文件交互式 HTML 诊断报告与控制台摘要生成器
"""
from __future__ import annotations

import html as html_lib
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("HtmlReporter")

__all__ = ["generate_html_report", "print_terminal_summary"]


def generate_html_report(session_dir: Path, meta: Dict[str, Any]) -> None:
    """生成 report.html 交互式单文件诊断报告"""
    p = Path(session_dir)
    p.mkdir(parents=True, exist_ok=True)
    html_file = p / "report.html"

    perf = meta.get("performance", {})
    detections = meta.get("detections", [])

    esc = html_lib.escape
    rows = []
    for det in detections:
        idx = det.get("index", 0)
        cname = det.get("class_name", "")
        cn_name = det.get("cn_name", cname)
        conf = float(det.get("conf", 0.0))
        match = det.get("match") or {}
        friendly = match.get("friendly_name") or det.get("name") or "-"
        sim = float(match.get("similarity", det.get("similarity", 0.0)))

        ocr = det.get("ocr") or {}
        raw_ocr = ocr.get("raw_text") or ""
        dec = ocr.get("decision") or {}
        sem = dec.get("semantic_meaning") or ""
        adv = dec.get("action_advice") or ""

        links = [
            f'<a href="{f}" target="_blank">{title}</a>'
            for f, title in (
                (det.get("crop_file"), "切片"),
                (det.get("gallery_template_file"), "模板"),
                (det.get("comparison_card_file"), "对比卡"),
            )
            if f
        ]
        link_str = " | ".join(links) if links else "-"

        rows.append(f"""
        <tr>
          <td>{idx}</td>
          <td>{esc(str(cn_name))} ({cname})</td>
          <td>{conf:.2f}</td>
          <td>{esc(str(friendly))}</td>
          <td>{sim * 100:.1f}%</td>
          <td>{link_str}</td>
          <td>{esc(str(raw_ocr))}</td>
          <td>{esc(str(sem))}<br><small>{esc(str(adv))}</small></td>
        </tr>
        """)

    table_body = "\n".join(rows) if rows else "<tr><td colspan='8'>未检测到有效目标</td></tr>"
    total_ms = perf.get("total_pipeline_ms", 0.0)

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>视觉感知诊断报告 - {meta.get("timestamp", "")}</title>
  <style>
    body {{ font-family: sans-serif; background: #12141a; color: #e6e8ee; padding: 20px; }}
    h1 {{ color: #3b82f6; }}
    .stats {{ margin-bottom: 20px; color: #8892a4; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
    th, td {{ border: 1px solid #2c3240; padding: 8px 12px; text-align: left; }}
    th {{ background: #1a1d26; color: #06b6d4; }}
    tr:nth-child(even) {{ background: #161822; }}
    a {{ color: #3b82f6; text-decoration: none; }}
  </style>
</head>
<body>
  <h1>视觉感知全要素诊断报告</h1>
  <div class="stats">
    时间: {meta.get("datetime", "")} | 来源: {meta.get("source", "")} | 总耗时: {total_ms:.1f}ms
  </div>
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>类别</th>
        <th>置信度</th>
        <th>匹配名称</th>
        <th>相似度</th>
        <th>产物链接</th>
        <th>OCR 原文</th>
        <th>语义与动作</th>
      </tr>
    </thead>
    <tbody>
      {table_body}
    </tbody>
  </table>
</body>
</html>
"""
    html_file.write_text(html_content, encoding="utf-8")


def print_terminal_summary(meta: Dict[str, Any]) -> None:
    """在控制台打印简短 ASCII 摘要"""
    perf = meta.get("performance", {})
    detections = meta.get("detections", [])
    print("=" * 60)
    print(f"感知报告摘要 | 来源: {meta.get('source', '')} | 目标数: {len(detections)}")
    for d in detections:
        match_info = d.get("match") or {}
        name = d.get("name") or match_info.get("friendly_name") or d.get("class_name")
        conf = float(d.get("conf", 0.0))
        sim = float(d.get("similarity", match_info.get("similarity", 0.0)))
        print(f" - [{d.get('class_name')}] {name} (conf={conf:.2f}, sim={sim:.2f})")
    print(f"标注图路径: {meta.get('annotated_path', '')}")
    print(f"总流水线耗时: {perf.get('total_pipeline_ms', 0.0):.1f}ms")
    print("=" * 60)
