# -*- coding: utf-8 -*-
"""captures 目录清理与角色切片合并归档。"""
from __future__ import annotations
import pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import ensure_paths, get_logger
ensure_paths()
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
LOG = get_logger("CaptureCleaner")
ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]; CAPTURES_DIR = ROOT_DIR / "captures"; SESSIONS_DIR = CAPTURES_DIR / "recognizer_sessions"; ROLE_CROPS_DIR = CAPTURES_DIR / "role_crops"; HISTORY_DIR = CAPTURES_DIR / "history"; TEST_SAMPLES_DIR = CAPTURES_DIR / "test_samples"
def run_cleanup():
    LOG.info("=== 开始执行 captures 目录清理与合并归档 ==="); role_crop_count = raw_count = annotated_count = 0
    for d in (ROLE_CROPS_DIR, HISTORY_DIR, TEST_SAMPLES_DIR): d.mkdir(parents=True, exist_ok=True)
    if SESSIONS_DIR.exists():
        for sess in sorted(SESSIONS_DIR.glob("session_*")):
            ts = sess.name.replace("session_", ""); crops_dir = sess / "crops"
            for crop_file in (crops_dir.glob("*.png") if crops_dir.exists() else []):
                if (name := crop_file.name) and ("slot_front" in name or "前台角色" in name or "slot_bench" in name or "后台角色" in name): shutil.copy2(crop_file, ROLE_CROPS_DIR / f"{ts}_{name}"); role_crop_count += 1
            raw_path, annotated_path = sess / "raw_capture.png", sess / "annotated_capture.png"
            if raw_path.exists(): shutil.copy2(raw_path, HISTORY_DIR / f"raw_{ts}.png"); raw_count += 1
            if annotated_path.exists(): shutil.copy2(annotated_path, HISTORY_DIR / f"annotated_{ts}.png"); annotated_count += 1
        LOG.info(f"✅ 已成功迁移归档角色切片: {role_crop_count} 张 -> {ROLE_CROPS_DIR}"); LOG.info(f"✅ 已归档原始全景截图: {raw_count} 张, 标注识别大图: {annotated_count} 张 -> {HISTORY_DIR}")
    else: LOG.warning(f"未找到 {SESSIONS_DIR} 目录，跳过会话切片迁移。")
    copied = [shutil.copy2(f, TEST_SAMPLES_DIR / f.name) for f in (CAPTURES_DIR / f"2562x1479_{i:04d}.png" for i in range(19, 29)) if f.exists()]; LOG.info(f"✅ 已在 {TEST_SAMPLES_DIR} 保留 {len(copied)} 张典型离线测试截图。")
    deleted_loose_count = 0
    for loose_png in CAPTURES_DIR.glob("2562x1479_*.png"):
        try: loose_png.unlink(); deleted_loose_count += 1
        except Exception as e: LOG.warning(f"删除散落文件失败 {loose_png.name}: {e}")
    LOG.info(f"🧹 已清理根目录下历史散落的临时截图帧: {deleted_loose_count} 个")
    if SESSIONS_DIR.exists(): shutil.rmtree(SESSIONS_DIR, ignore_errors=True); LOG.info(f"🧹 已删除旧的冗余会话文件夹: {SESSIONS_DIR}")
    LOG.info("=== captures 目录清理与合并操作全部完成 ===")
def main(): run_cleanup()
if __name__ == "__main__":
    main()
