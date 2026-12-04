# -*- coding: utf-8 -*-
"""A:/YOLO/tools/season_harvester.py - 新赛季图库自动化采集 (harvest) 与静态校验 (validate) 唯一规范实现。"""
import argparse, logging, os, sys; from pathlib import Path; from typing import Generator, List, Optional, Set, Tuple, Union; import cv2, numpy as np
_YOLO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(_YOLO_ROOT)); from deep_metric.paths import APP_DIR as _APP_DIR; sys.path.insert(0, str(_APP_DIR))
from utils.image_io import imread_unicode, imwrite_unicode
try: from core.infra.config import get_gallery_dir, get_yolo_home, get_yolo_weights
except ImportError: get_gallery_dir = get_yolo_home = get_yolo_weights = None
try: from core.season.manager import SeasonAssetManager, get_season_manager
except ImportError: SeasonAssetManager = get_season_manager = None
logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(name)s: %(message)s"); logger = logging.getLogger("SeasonHarvester")
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".webm"}; IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def _iter_frames(source_path: Union[str, Path], frame_step: int = 15) -> Generator[Tuple[str, np.ndarray], None, None]:
    """流式生成器：从视频文件或图片目录逐帧产出 (stem_name, frame)，内存恒定 1 帧。"""; path_obj = Path(source_path)
    if frame_step <= 0: raise ValueError(f"frame_step 必须为正整数，当前: {frame_step}")
    if not path_obj.exists(): logger.error(f"数据源路径不存在: {path_obj}"); return
    suffix = path_obj.suffix.lower()
    if path_obj.is_file() and suffix not in VIDEO_EXTS:
        img = imread_unicode(path_obj) if suffix in IMAGE_EXTS else None
        if img is not None: yield path_obj.stem, img
        return
    if path_obj.is_dir():
        for item in sorted(path_obj.iterdir()):
            img = imread_unicode(item) if item.is_file() and item.suffix.lower() in IMAGE_EXTS else None
            if img is not None: yield item.stem, img
        return
    cap, frame_idx = cv2.VideoCapture(str(path_obj)), 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            if frame_idx % frame_step == 0: yield f"{path_obj.stem}_f{frame_idx}", frame
            frame_idx += 1
    finally: cap.release()

def _match_candidate_name(combined_text: str, candidates: Set[str]) -> Optional[str]:
    """将 OCR 文本安全对齐到候选名称集合（优先精确及最长匹配，防空串命中）。"""
    if not combined_text or not candidates: return None
    if combined_text in candidates: return combined_text
    if len(combined_text) < 2: return None
    for cname in sorted(candidates, key=len, reverse=True):
        if cname in combined_text or combined_text in cname: return cname
    return None

def _next_variant_path(target_dir: Path, canonical_name: str) -> Path:
    """生成与 get_canonical_label() 匹配的递增变体文件名 `<name>_v<idx>.png`。"""; idx = 1
    while (target_dir / f"{canonical_name}_v{idx}.png").exists(): idx += 1
    return target_dir / f"{canonical_name}_v{idx}.png"

def _detect_season_dir() -> Optional[Path]:
    """从 SR_PROJECT_ROOT/assets/seasons 的 active_season.yaml 推断当前赛季目录。"""; sr_root = os.environ.get("SR_PROJECT_ROOT")
    if not sr_root: return None
    seasons_root = Path(sr_root) / "assets" / "seasons"; active_yaml = seasons_root / "active_season.yaml"
    if active_yaml.exists():
        try:
            import yaml; cfg = yaml.safe_load(active_yaml.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg.get("active_season"):
                cand = seasons_root / str(cfg["active_season"]).strip()
                if cand.exists(): return cand
        except Exception: pass
    cand_s2 = seasons_root / "season_2"; return cand_s2 if cand_s2.exists() else None

class SeasonHarvester:
    """新赛季图库自动化采集与静态校验器。"""

    def __init__(self, season_dir: Optional[Union[str, Path]] = None) -> None:
        """解析赛季目录并装配 SeasonAssetManager，缺失时降级为默认资产路径。"""; self._explicit_season_dir = season_dir is not None; resolved = Path(season_dir) if self._explicit_season_dir else _detect_season_dir()
        if SeasonAssetManager is None: self.season_mgr, self.season_dir = None, resolved or (_APP_DIR / "assets" / "seasons" / "season_2")
        else:
            self.season_mgr = SeasonAssetManager(season_dir=resolved) if resolved is not None else (get_season_manager() if get_season_manager is not None else SeasonAssetManager())
            self.season_dir = Path(self.season_mgr.season_dir)
        logger.info(f"SeasonHarvester 初始化就绪 [赛季目录: {self.season_dir}]")

    def _resolve_default_gallery_dir(self) -> Path:
        """优先使用全局图库目录，否则回退赛季包内 gallery。"""
        if not self._explicit_season_dir and get_gallery_dir is not None:
            try: return Path(get_gallery_dir())
            except Exception: pass
        return self.season_dir / "gallery"

    @staticmethod
    def _resolve_yolo_weights() -> Path:
        """按全局配置 / 生产模型 / 基模顺序解析 YOLO 权重。"""
        if get_yolo_weights is not None:
            try:
                w_path = Path(get_yolo_weights())
                if w_path.exists(): return w_path
            except Exception: pass
        custom_best = _YOLO_ROOT / "runs" / "my_model" / "weights" / "best.pt"
        if custom_best.exists(): return custom_best
        yolo_home = Path(get_yolo_home()) if get_yolo_home is not None else _YOLO_ROOT
        candidates = [yolo_home / "weights" / "yolo11s.pt", yolo_home / "weights" / "yolo11n.pt", yolo_home / "weights" / "yolo26n.pt", _YOLO_ROOT / "weights" / "yolo11n.pt", _YOLO_ROOT / "yolo11n.pt"]
        return next((p for p in candidates if p.exists()), candidates[0])

    def harvest(self, source_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> int:
        """采集 slot_shop / slot_bench / slot_front / slot_item 候选裁切图并返回成功归档数量。"""; source_path = Path(source_path)
        if not source_path.exists(): logger.error(f"采集数据源不存在，终止采集: {source_path}"); return 0
        out_dir = Path(output_dir) if output_dir else self._resolve_default_gallery_dir()
        characters_dir, characters_low_dir, items_dir = out_dir / "characters", out_dir / "characters_low", out_dir / "items"
        for target_p in (characters_dir, characters_low_dir, items_dir): target_p.mkdir(parents=True, exist_ok=True)
        logger.info(f"开始从数据源 {source_path} 采集模板并归档至 {out_dir}..."); yolo_weights = self._resolve_yolo_weights(); logger.info(f"加载 YOLO 检测模型: {yolo_weights}"); from ultralytics import YOLO
        try: from core.perception.ocr_engine import RapidOCREngine
        except ImportError: from rapid_ocr.ocr_engine import RapidOCREngine
        yolo_model, ocr_engine = YOLO(str(yolo_weights)), RapidOCREngine(); target_classes = {5: "slot_front", 6: "slot_bench", 7: "slot_shop", 8: "slot_item"}
        manifest = self.season_mgr.manifest if self.season_mgr else None; char_names = set(manifest.characters) if manifest else set()
        item_names = set(manifest.equipment) if manifest else set(); harvested_count = frame_count = 0
        for _stem_name, frame in _iter_frames(source_path, frame_step=15):
            frame_count += 1; h, w = frame.shape[:2]; results = yolo_model(frame, conf=0.45, imgsz=1280, verbose=False)
            if not results or results[0].boxes is None: continue
            for box in results[0].boxes:
                cls_name = target_classes.get(int(box.cls[0].item()))
                if not cls_name: continue
                x1, y1, x2, y2 = (int(v.item()) for v in box.xyxy[0]); x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if (x2 - x1) < 20 or (y2 - y1) < 20: continue
                crop = frame[y1:y2, x1:x2]; ocr_res, _ = ocr_engine.detect_and_recognize(crop); combined_text = "".join([d["text"] for d in ocr_res]).replace(" ", "")
                if not combined_text: continue
                is_item = cls_name == "slot_item"; candidates = item_names if is_item else char_names; matched = _match_candidate_name(combined_text, candidates)
                if not matched and self.season_mgr:
                    resolver = self.season_mgr.resolve_equipment_name if is_item else self.season_mgr.resolve_character_name; matched = resolver(combined_text)
                    matched = matched if matched in candidates else None
                if not matched: continue
                if is_item: harvested_count += bool(imwrite_unicode(_next_variant_path(items_dir, matched), crop)); continue
                ch, cw = crop.shape[:2]; center_crop = crop[int(ch * 0.12):int(ch * 0.70), int(cw * 0.14):int(cw * 0.82)]
                target_dir = characters_dir if cls_name == "slot_shop" else characters_low_dir
                harvested_count += bool(imwrite_unicode(_next_variant_path(target_dir, matched), center_crop if center_crop.size > 0 else crop))
        logger.info(f"模板采集完成: 共流式处理 {frame_count} 帧，成功提取并归档 {harvested_count} 份模板资产至 {out_dir}。"); return harvested_count

    def validate(self) -> bool:
        """静态校验赛季资产齐备性、配方闭合性与 DeepMetric 两两特征余弦冲突矩阵 (> 0.92)。"""; logger.info(f"开始静态校验赛季资产 [赛季目录: {self.season_dir}]..."); errors: List[str] = []; warnings: List[str] = []
        if not self.season_mgr or not self.season_mgr.manifest: logger.error("  [ERROR] 未成功加载 SeasonAssetManager 或赛季清单不存在！"); logger.error("❌ 静态校验未通过！"); return False
        manifest = self.season_mgr.manifest
        if not manifest.characters: errors.append("角色表 (characters.json) 为空或未加载任何角色！")
        else: logger.info(f"角色齐备性检查通过: 共 {len(manifest.characters)} 名角色。")
        if not manifest.bonds: warnings.append("羁绊表 (bonds.json) 为空或未加载！")
        else: logger.info(f"羁绊齐备性检查通过: 共 {len(manifest.bonds)} 个羁绊。")
        if not manifest.equipment: errors.append("装备表 (equipment.json) 为空！")
        else: logger.info(f"装备齐备性检查通过: 共 {len(manifest.equipment)} 件装备。")
        recipe_count = len(self.season_mgr._recipe_lookup) if hasattr(self.season_mgr, "_recipe_lookup") else 0; logger.info(f"已展开多源装备合成配方: {recipe_count} 条。")
        if recipe_count == 0: warnings.append("未发现任何装备合成配方！")
        else:
            for (item_a, item_b), product in self.season_mgr._recipe_lookup.items():
                if product not in manifest.equipment: warnings.append(f"配方产物 [{product}] 未在装备表中定义！(原料: {item_a} + {item_b})")
        for char_name, char_cfg in manifest.characters.items():
            for mb in getattr(char_cfg, "multi_bonds", []):
                if mb not in manifest.bonds: warnings.append(f"角色 [{char_name}] 所属羁绊 [{mb}] 未在羁绊表中登记！")
            indep = getattr(char_cfg, "independent_bond", None)
            if indep and indep not in manifest.bonds: warnings.append(f"角色 [{char_name}] 独立羁绊 [{indep}] 未在羁绊表中登记！")
        gallery_paths: List[Path] = [self.season_dir / "gallery", _YOLO_ROOT / "deep_metric" / "gallery"]
        if get_gallery_dir is not None:
            try: gallery_paths.append(Path(get_gallery_dir()))
            except Exception: pass
        active_gallery = next((gp for gp in gallery_paths if gp.exists() and any(gp.iterdir())), None)
        if not active_gallery: warnings.append("未找到可用图库目录，图库特征校验跳过。")
        else:
            logger.info(f"开始图库特征与余弦冲突矩阵校验: {active_gallery}")
            try:
                from deep_metric.metric_engine import DeepMetricEngine; metric_engine = DeepMetricEngine(gallery_dir=active_gallery)
                if hasattr(metric_engine, "gallery") and hasattr(metric_engine.gallery, "features"):
                    feats, labels, cats = metric_engine.gallery.features, metric_engine.gallery.canonical_labels, metric_engine.gallery.categories
                    if feats is not None and len(feats) > 0:
                        sim_matrix = feats @ feats.T
                        conflicts = [(cats[int(i)], labels[int(i)], labels[int(j)], float(sim_matrix[int(i), int(j)])) for i, j in np.argwhere(np.triu(sim_matrix, k=1) > 0.92) if cats[int(i)] == cats[int(j)] and labels[int(i)] != labels[int(j)]]
                        logger.info(f"余弦冲突矩阵计算完毕: 共比对 {len(labels)} 份模板，检出高相似冲突对数: {len(conflicts)}")
                        for cat, la, lb, sim in conflicts: warnings.append(f"特征余弦冲突告警 (sim={sim:.3f} > 0.92) [{cat}]: [{la}] 与 [{lb}] 视觉特征高度重叠！")
            except Exception as exc: warnings.append(f"DeepMetric 图库特征余弦比对异常: {exc}")
        for line in (f"============== 赛季资产校验报告 ==============", f"角色总数: {len(manifest.characters)}", f"装备总数: {len(manifest.equipment)}", f"合成配方: {recipe_count}", f"错误 (Errors): {len(errors)}", f"警告 (Warnings): {len(warnings)}"):
            logger.info(line)
        for w in warnings[:15]: logger.warning(f"  [WARN] {w}")
        if len(warnings) > 15: logger.warning(f"  ... 另有 {len(warnings) - 15} 项警告省略")
        for e in errors: logger.error(f"  [ERROR] {e}")
        if errors: logger.error("❌ 静态校验未通过！"); return False
        logger.info("✅ 静态校验 100% 通过！"); return True

def main() -> None:
    """命令行主入口。"""; parser = argparse.ArgumentParser(description="新赛季图库自动化采集与静态校验器")
    parser.add_argument("--mode", choices=["harvest", "validate"], default="validate", help="执行模式: harvest (视频/截图切片采集) 或 validate (静态闭环与特征冲突校验)")
    parser.add_argument("--season-dir", type=str, default="", help="赛季资源包根目录"); parser.add_argument("--source", type=str, default="", help="采集数据源路径 (截图目录或视频文件)")
    parser.add_argument("--output", type=str, default="", help="采集输出目录"); args = parser.parse_args(); harvester = SeasonHarvester(season_dir=Path(args.season_dir) if args.season_dir else None)
    if args.mode == "validate": sys.exit(0 if harvester.validate() else 1)
    if not args.source: logger.error("harvest 模式必须指定 --source 路径！"); sys.exit(1)
    harvester.harvest(source_path=Path(args.source), output_dir=Path(args.output) if args.output else None)

if __name__ == "__main__": main()
