# -*- coding: utf-8 -*-
"""
clean_and_consolidate_captures.py - captures 文件夹清理与角色切片合并工具

功能：
1. 建立角色切片总文件夹 captures/role_crops，将所有历史会话中的前台/后台角色切片统一提取并归档；
2. 建立屏幕历史文件夹 captures/history，将历史原图与标注图统一带时间戳归档；
3. 保留 captures/test_samples 存放离线测试典型图片；
4. 清理 captures/ 下散落的 1300+ 冗余临时大图及 recognizer_sessions/ 目录，彻底释放磁盘空间。
"""

import os
import sys
import shutil
import logging
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger("CaptureCleaner")

ROOT_DIR = Path(__file__).resolve().parents[2]
CAPTURES_DIR = ROOT_DIR / "captures"
SESSIONS_DIR = CAPTURES_DIR / "recognizer_sessions"

ROLE_CROPS_DIR = CAPTURES_DIR / "role_crops"
HISTORY_DIR = CAPTURES_DIR / "history"
TEST_SAMPLES_DIR = CAPTURES_DIR / "test_samples"


def run_cleanup():
    logger.info("=== 开始执行 captures 目录清理与合并归档 ===")
    
    ROLE_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    TEST_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 迁移提取所有角色切片
    role_crop_count = 0
    raw_count = 0
    annotated_count = 0

    if SESSIONS_DIR.exists():
        for sess in sorted(SESSIONS_DIR.glob("session_*")):
            ts = sess.name.replace("session_", "")
            
            # 迁移角色切片
            crops_dir = sess / "crops"
            if crops_dir.exists():
                for crop_file in crops_dir.glob("*.png"):
                    name = crop_file.name
                    is_front = ("slot_front" in name or "前台角色" in name)
                    is_bench = ("slot_bench" in name or "后台角色" in name)
                    if is_front or is_bench:
                        # 规范化目标名称
                        target_name = f"{ts}_{name}"
                        target_path = ROLE_CROPS_DIR / target_name
                        shutil.copy2(crop_file, target_path)
                        role_crop_count += 1

            # 迁移原图与标注图
            raw_path = sess / "raw_capture.png"
            if raw_path.exists():
                shutil.copy2(raw_path, HISTORY_DIR / f"raw_{ts}.png")
                raw_count += 1

            annotated_path = sess / "annotated_capture.png"
            if annotated_path.exists():
                shutil.copy2(annotated_path, HISTORY_DIR / f"annotated_{ts}.png")
                annotated_count += 1

        logger.info(f"✅ 已成功迁移归档角色切片: {role_crop_count} 张 -> {ROLE_CROPS_DIR}")
        logger.info(f"✅ 已归档原始全景截图: {raw_count} 张, 标注识别大图: {annotated_count} 张 -> {HISTORY_DIR}")
    else:
        logger.warning(f"未找到 {SESSIONS_DIR} 目录，跳过会话切片迁移。")

    # 2. 备份提取典型的离线测试样本 (0019 ~ 0028)
    sample_count = 0
    for i in range(19, 29):
        sample_name = f"2562x1479_{i:04d}.png"
        sample_file = CAPTURES_DIR / sample_name
        if sample_file.exists():
            shutil.copy2(sample_file, TEST_SAMPLES_DIR / sample_name)
            sample_count += 1
    logger.info(f"✅ 已在 {TEST_SAMPLES_DIR} 保留 {sample_count} 张典型离线测试截图。")

    # 3. 清除 captures/ 根目录下散落的 1314 张历史提取帧图片
    deleted_loose_count = 0
    for loose_png in CAPTURES_DIR.glob("2562x1479_*.png"):
        try:
            loose_png.unlink()
            deleted_loose_count += 1
        except Exception as e:
            logger.warning(f"删除散落文件失败 {loose_png.name}: {e}")
    logger.info(f"🧹 已清理根目录下历史散落的临时截图帧: {deleted_loose_count} 个")

    # 4. 删除原有的 recognizer_sessions/ 目录
    if SESSIONS_DIR.exists():
        shutil.rmtree(SESSIONS_DIR, ignore_errors=True)
        logger.info(f"🧹 已删除旧的冗余会话文件夹: {SESSIONS_DIR}")

    logger.info("=== captures 目录清理与合并操作全部完成 ===")


def main():
    run_cleanup()

if __name__ == "__main__":
    main()
