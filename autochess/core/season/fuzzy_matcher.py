"""core/season/fuzzy_matcher.py - 赛季通用卡牌四级模糊对齐引擎 (统一经由 DataRepository 加载)"""
from __future__ import annotations
import difflib, logging, re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from core.infra.config import get_data_dir
from core.season.repository import DataRepository, get_data_repository
logger = logging.getLogger("FuzzyCardMatcher")
_CLEAN_RE = re.compile(r"[\s，。、：:!！【】\[\]（）\(\)·\-—~～\?？]+")
# 策略/环境卡高频游戏术语 OCR 形近字纠偏表（仅限高置信度无歧义替换）
_OCR_GAME_TERM_CORRECTIONS: Tuple[Tuple[str, str], ...] = ( ("会币", "金币"), ("全币", "金币"), ("金市", "金币"), ("经脸", "经验"), ("刷斩", "刷新"), ("装各", "装备"), ("羁佯", "羁绊"), ("人囗", "人口"), ("角包", "角色"))
def normalize_card_text(text: str) -> str:
    if not text: return ""
    cleaned = _CLEAN_RE.sub("", text).strip()
    for wrong, right in _OCR_GAME_TERM_CORRECTIONS:
        if wrong in cleaned: cleaned = cleaned.replace(wrong, right)
    return cleaned
def best_window_ratio(query: str, text: str, *, short_margin: int = 3, normalize: bool = False) -> float:
    """短标题 query 在文本 text 中的最佳局部相似度（短文本全串比对，长文本等长滑窗）。"""
    q = normalize_card_text(query) if normalize else str(query or ""); t = normalize_card_text(text) if normalize else str(text or "")
    if not q or not t: return 0.0
    qlen = len(q)
    if len(t) <= qlen + max(0, int(short_margin)): return difflib.SequenceMatcher(None, q, t).ratio()
    best = 0.0
    for i in range(0, len(t) - qlen + 1):
        sm = difflib.SequenceMatcher(None, q, t[i : i + qlen])
        if sm.real_quick_ratio() <= best: continue
        r = sm.ratio()
        if r > best:
            best = r
            if best >= 1.0: break
    return best
class FuzzyCardMatcher:
    """通用卡牌四级模糊匹配器（同时支持投资环境与投资策略知识库）"""
    def __init__(self, db_filename: str, custom_path: Optional[str] = None, season_data_dir: Optional[Path] = None, legacy_data_dir: Optional[Path] = None, kind_label: str = "卡牌") -> None:
        self.db_filename = db_filename; self.kind_label = kind_label; self.workspace_root = Path(__file__).resolve().parent.parent.parent; self.legacy_data_dir = Path(legacy_data_dir) if legacy_data_dir is not None else Path(get_data_dir())
        self.season_data_dir = Path(season_data_dir) if season_data_dir is not None else self._detect_active_season_data_dir(); self.db_path = self._resolve_db_path(custom_path); self._repo: DataRepository = get_data_repository(self.db_path.parent); self._entries: Dict[str, Dict[str, Any]] = {}; self.title_list: List[str] = []
        self._clean_titles: List[Tuple[str, str]] = []; self._clean_title_to_raw: Dict[str, str] = {}; self._desc_cache: List[Tuple[str, str]] = []; self._fuzzy_memo: Dict[str, Tuple[str, float]] = {}; self._load_database()
    def _detect_active_season_data_dir(self) -> Optional[Path]:
        seasons_root = self.workspace_root / "assets" / "seasons"
        if seasons_root.exists():
            cfg = get_data_repository(seasons_root).get_yaml("active_season.yaml", default={})
            if isinstance(cfg, dict) and cfg.get("active_season"):
                cand = seasons_root / str(cfg["active_season"]).strip() / "data"
                if cand.exists(): return cand
        return None
    @property
    def entries(self) -> Dict[str, Dict[str, Any]]: return self._entries
    @entries.setter
    def entries(self, val: Dict[str, Dict[str, Any]]) -> None: self._entries = dict(val) if val else {}; self._rebuild_indexes()
    def _rebuild_indexes(self) -> None:
        self._fuzzy_memo = {}; self.title_list = sorted(list(self._entries.keys()), key=lambda t: len(t), reverse=True); self._clean_titles = [(t, normalize_card_text(t)) for t in self.title_list]; clean_to_raw: Dict[str, str] = {}
        for raw_t, clean_t in self._clean_titles:
            if clean_t and clean_t not in clean_to_raw: clean_to_raw[clean_t] = raw_t
        self._clean_title_to_raw = clean_to_raw; self._desc_cache = [(t, normalize_card_text(info.get("description", ""))) for t, info in self._entries.items()]
    def _resolve_db_path(self, custom_path: Optional[str]) -> Path:
        if custom_path:
            p = Path(custom_path)
            if p.exists(): return p
        data_file = self.legacy_data_dir / self.db_filename
        if data_file.exists(): return data_file
        if self.season_data_dir is not None:
            season_file = self.season_data_dir / self.db_filename
            if season_file.exists(): return season_file
        docs_file = self.workspace_root / "docs" / self.db_filename
        if docs_file.exists(): return docs_file
        raise FileNotFoundError(f"未找到{self.kind_label}权重库: {self.db_filename}")
    def _load_database(self) -> None:
        try:
            raw = self._repo.get_json(self.db_path.name, default={})
            if not isinstance(raw, dict): raw = {}
            self.entries = raw.get("by_title", {}); t_summary = raw.get("tier_summary", {})
            logger.info("%s知识库加载完成: %d 项 | 数据源: %s | T度分布: T0=%s, T1=%s, T2=%s", self.kind_label, len(self._entries), self.db_path, t_summary.get("T0", 0), t_summary.get("T1", 0), t_summary.get("T2", 0))
        except Exception as e: logger.error(f"加载{self.kind_label}权重数据失败: {e}", exc_info=True); self.entries = {}
    def reload(self) -> None: self._repo.invalidate(self.db_path.name); self._load_database()
    def _hit(self, title: str, match_type: str, score: float, fuzzy: Optional[float] = None):
        item = self._entries[title].copy(); item["title"] = title; item["match_type"] = match_type
        if fuzzy is not None: item["fuzzy_score"] = fuzzy
        return item, score
    def match(self, raw_text: str, tokens: Optional[List[Dict[str, Any]]] = None) -> Tuple[Optional[Dict[str, Any]], float]:
        if not self.entries: return None, 0.0
        clean_text = normalize_card_text(raw_text); token_texts: List[str] = []
        for t in (tokens or ()):
            txt = t.get("text", "").strip() if isinstance(t, dict) else str(t).strip()
            if txt:
                clean_tok = normalize_card_text(txt)
                if clean_tok: token_texts.append(clean_tok)
        entries = self.entries; clean_to_raw = getattr(self, "_clean_title_to_raw", None)
        for t_str in token_texts:
            if t_str in entries: return self._hit(t_str, "exact_token", 1.0)
            if clean_to_raw is not None:
                raw_title = clean_to_raw.get(t_str)
                if raw_title and raw_title in entries: return self._hit(raw_title, "exact_token", 1.0)
        for title, clean_title in self._clean_titles:
            if len(clean_title) >= 2 and (clean_title in clean_text or any(clean_title in t_str for t_str in token_texts)): return self._hit(title, "substring", 0.95)
        if token_texts: candidate_tokens = list(dict.fromkeys(token_texts[:4]))
        else:
            candidate_tokens = [clean_text[:12]] if clean_text else []
            if len(clean_text) > 6 and raw_text:
                for part in re.split(r"[\s\r\n]+", str(raw_text).strip())[:3]:
                    clean_part = normalize_card_text(part)
                    if len(clean_part) >= 2 and clean_part not in candidate_tokens: candidate_tokens.append(clean_part)
                for k in (4, 5, 6, 8):
                    prefix = clean_text[:k]
                    if len(prefix) >= 2 and prefix not in candidate_tokens: candidate_tokens.append(prefix)
        best_title: Optional[str] = None; best_score = 0.0; memo = getattr(self, "_fuzzy_memo", None)
        if memo is None: memo = self._fuzzy_memo = {}
        seq_matcher = difflib.SequenceMatcher; clean_titles = self._clean_titles
        for cand in candidate_tokens:
            len_cand = len(cand)
            if len_cand < 2: continue
            cached = memo.get(cand)
            if cached is not None: cand_title, cand_score = cached
            else:
                cand_title, cand_score = None, 0.0
                for title, clean_title in clean_titles:
                    len_ct = len(clean_title)
                    if len_ct == 0: continue
                    min_len = len_cand if len_cand < len_ct else len_ct; sum_len = len_cand + len_ct
                    if cand_score >= 0.70:
                        if 2.0 * min_len <= cand_score * sum_len: continue
                    elif 2.0 * min_len < 0.70 * sum_len: continue
                    sm = seq_matcher(None, cand, clean_title)
                    if sm.real_quick_ratio() <= cand_score: continue
                    ratio = sm.ratio()
                    if ratio > cand_score: cand_score = ratio; cand_title = title
                if cand_title is not None:
                    if len(memo) >= 512: memo.clear()
                    memo[cand] = (cand_title, cand_score)
            if cand_title is not None and cand_score > best_score and cand_score >= 0.70: best_score = cand_score; best_title = cand_title
        if best_title and best_score >= 0.70: return self._hit(best_title, "fuzzy", round(best_score, 3), round(best_score, 3))
        for title, norm_desc in self._desc_cache:
            if len(norm_desc) >= 8:
                desc_sub = norm_desc[:12]
                if desc_sub and desc_sub in clean_text: return self._hit(title, "description_sub", 0.85)
                if len(clean_text) >= 8 and clean_text in norm_desc: return self._hit(title, "description_contains", 0.82)
        if len(clean_text) >= 6:
            best_desc_title: Optional[str] = None; best_desc_score = second_desc_score = 0.0; query_slice = clean_text[:28]
            for title, norm_desc in self._desc_cache:
                if len(norm_desc) < 6: continue
                ratio = best_window_ratio(query_slice, norm_desc, short_margin=4, normalize=False)
                if ratio > best_desc_score: second_desc_score = best_desc_score; best_desc_score = ratio; best_desc_title = title
                elif ratio > second_desc_score: second_desc_score = ratio
            if best_desc_title is not None and (best_desc_score >= 0.68 or ( best_desc_score >= 0.56 and (best_desc_score - second_desc_score) >= 0.04)):
                return self._hit(best_desc_title, "description_fuzzy", round(min(0.80, best_desc_score), 3), round(best_desc_score, 3))
        return None, 0.0
    def get_by_title(self, title: str) -> Optional[Dict[str, Any]]: return self.entries.get(title)
class ProtagonistHaloMatcher(FuzzyCardMatcher):
    """主角光环知识库模糊匹配器（加载 data/protagonist_halo_weights.json，空库时安全返回无匹配）"""
    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        super().__init__(db_filename="protagonist_halo_weights.json", custom_path=str(db_path) if db_path is not None else None, kind_label="主角光环")
        self.default_satisfactory_weight: float = 80.0; self._load_meta_threshold()
    def _load_meta_threshold(self) -> None:
        if not self.db_path or not self.db_path.exists(): return
        try:
            raw = self._repo.get_json(self.db_path.name, default={})
            if isinstance(raw, dict):
                val = raw.get("default_satisfactory_weight")
                if val is not None: self.default_satisfactory_weight = float(val)
        except Exception: pass
_RE_STAGE_CODE = re.compile(r"(\d+)\s*[-－—~～/／]\s*(\d+)")
def extract_stage_code(raw_text: str) -> Optional[str]:
    """从 num_stage OCR 文本中提取标准 X-Y 阶段节点字符串（如 1-3、2-4）"""
    if not raw_text: return None
    m = _RE_STAGE_CODE.search(str(raw_text).strip()); return f"{int(m.group(1))}-{int(m.group(2))}" if m else None
def load_stage_schedule(schedule_path: Optional[Union[str, Path]] = None) -> Dict[str, List[str]]:
    """通过 DataRepository (mtime_ns 缓存) 读取 data/stage_schedule.json 阶段节点调度表"""
    keys = ("supply_stages", "boss_stages", "encounter_stages"); default_out: Dict[str, List[str]] = {k: [] for k in keys}
    if schedule_path is not None:
        p = Path(schedule_path)
        if not p.exists(): return default_out
        raw = get_data_repository(p.parent).get_json(p.name, default={})
    else:
        repo = get_data_repository()
        if not repo.exists("stage_schedule.json"): return default_out
        raw = repo.get_json("stage_schedule.json", default={})
    if not isinstance(raw, dict): return default_out
    return {k: [c for it in (raw.get(k) or []) for c in [(extract_stage_code(str(it)) or str(it).strip())] if c] for k in keys}
__all__ = ["normalize_card_text", "best_window_ratio", "FuzzyCardMatcher", "ProtagonistHaloMatcher", "extract_stage_code", "load_stage_schedule"]
