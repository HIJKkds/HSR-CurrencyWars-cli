# -*- coding: utf-8 -*-
"""
tools/apply_cleaned_opening_conditions.py - 基于用户拍板的别名词表与边界口径，
将 DSH 零臆断清洗草稿 (`opening_conditions_cleaned_draft.jsonl`) 与 114 套官方 V4.7 攻略
做确定性第二轮语义回填并更新 `data/ml/official_curated_lineups.jsonl`。
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.ml.schema import GuideLineupRecord, OpeningConditionSpec, load_lineup_records_jsonl, save_lineup_records_jsonl

ORIG_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"
DRAFT_PATH = PROJECT_ROOT / "data" / "ml" / "opening_conditions_cleaned_draft.jsonl"
BACKUP_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.pre_clean.bak.jsonl"
# Batch 2（新增 146 套）的 post_id 清单。用于对新增条目启用「语义草稿优先」护栏：
# 这些条目的 required_opening_roles / opening_transition_bonds 以人工清洗草稿为准，
# 不再由正则从 description 二次推断，避免「没有X / 还没有输 / 如果没有X就换」等
# 否定/替换语气被误判成硬性开局条件。
BATCH2_IDS_PATH = PROJECT_ROOT / "data" / "ml" / "opening_conditions_batch2_ids.json"

# ---------------------------------------------------------------------------
# 用户已逐项拍板的确定性词表映射（零臆断）
# ---------------------------------------------------------------------------

ROLE_ALIASES: Dict[str, str] = {
    "虚照": "星神★阿哈",
    "阿哈": "星神★阿哈",
    "啊哈": "星神★阿哈",
    "老杨": "瓦尔特",
    "周日": "星期日",
    "刻律": "刻律德菈",
    "刻率德菈": "刻律德菈",
    "刻夏": "那刻夏",
    "阿雅": "阿格莱雅",
    "狼尊": "银狼LV.999",
    "银狼LV999": "银狼LV.999",
    "银狼": "银狼LV.999",
    "连击狼": "银狼LV.999",
    "水鸟": "知更鸟·晴歌",
    "水砂": "砂金·戏浪",
    "bto": "波提欧",
    "BTO": "波提欧",
    "龙丹": "丹恒·饮月",
    "饮月": "丹恒·饮月",
    "盾丹": "丹恒·腾荒",
    "sp刃": "千冶·刃",
    "SP刃": "千冶·刃",
    "千冶刃": "千冶·刃",
    "千冶•刃": "千冶·刃",
    "干治刀": "千冶·刃",
    "火刀哥": "千冶·刃",
    "点刀哥": "刃",
    "老大": "不死途",
    "不死徒": "不死途",
    "提宝": "缇宝",
    "霍霍": "藿藿",
    "绯樱": "绯英",
    "小桂子": "桂乃芬",
    "桂神": "桂乃芬",
    "小敌": "万敌",
    "小白": "白厄",
    "托帕": "托帕&账账",
    "欢愉主": "开拓者",
    "主角": "开拓者",
    "姬子": "姬子·启行",
    "卡妈": "卡芙卡",
    "三月": "三月七",
}

# ---------------------------------------------------------------------------
# Batch 2（新增 146 套）零臆断补充别名。
# 硬约束：以下别名在原 114 套 description 中出现次数均为 0（已逐条核验），
# 因此单独成表、在既有别名扫描之后追加匹配，保证原 114 套的抽取结果与顺序
# 完全不变（回填结果与 Batch 1 逐字段一致）。每条均在同攻略 roles /
# main_carries / 阶段阵容中 100% 交叉印证。
# 注：「静流」为镜流错别字，但该攻略 roles 未列镜流，无法 100% 印证，
# 故不写入别名表，已记入 opening_conditions_questions_batch2.md 待拍板。
# ---------------------------------------------------------------------------

ROLE_ALIASES_BATCH2: Dict[str, str] = {
    "剑三月": "三月七",      # 【1巡海游侠3追击】瓦尔特不动脑轮椅队 /【1巡海游侠3小小巨人】老杨神力
    "小三月": "三月七",      # 【2双龙吟8开拓银轨】开拓银轨 /【3星核猎手3持续伤害】渐冻寒潮
    "那老师": "那刻夏",      # 【4连击3奇兽花园】梦境转那刻夏
    "夏师": "那刻夏",        # 【2连击2小小巨人】第134次轮回结束的前夜
    "千刃": "千冶·刃",       # 【1巡海游侠4群攻】一e秒了？核爆大黑塔
    "周天哥": "星期日",      # 【5幻月游戏5欢愉】看我英小妹大吸特吸
    "瑕蝶": "遐蝶",          # 【7奇兽花园6召唤】完整记忆队 错别字
    # 以下由用户于 Batch 2 复核逐条拍板入表：
    "鲨鲨": "波提欧",        # 【6击破2仙舟舰队】鲨鲨超级击破
    "刀哥": "刃",            # 【4小小巨人2群攻】刀哥A820（注：火刀哥→千冶·刃 优先匹配）
    "芝麻酥": "刃",          # 【6反击2云上五骁】牢刃起尸流
    "静流": "镜流",          # 【6星间旅人5小小巨人】静流错别字
    "nkx": "那刻夏",         # 英文缩写
    "NKX": "那刻夏",         # 英文缩写
}

MULTI_ROLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "4火狼爻真": ("火花", "银狼LV.999", "爻光", "真珠"),
    "真主爻": ("真珠", "开拓者", "爻光"),
    "狼爻": ("银狼LV.999", "爻光"),
    "没有爻和主": ("爻光", "开拓者"),
}

BOND_ALIASES: Dict[str, str] = {
    "dot": "持续伤害",
    "DoT": "持续伤害",
    "DOT": "持续伤害",
    "持续": "持续伤害",
    "奇美拉": "奇兽花园",
    "奇兽": "奇兽花园",
    "仙舟": "仙舟舰队",
    "星穹列车": "开拓银轨",
    "列车": "开拓银轨",
    "开拓": "开拓银轨",
    "云五": "云上五骁",
    "云上": "云上五骁",
    "幻月": "幻月游戏",
    "迷境饭": "黄金大饭店",
    "饭店": "黄金大饭店",
    "千星": "千星商会",
    "商会": "千星商会",
    "星旅": "星间旅人",
    "旅人": "星间旅人",
    "少女": "少女乐队",
    "少乐": "少女乐队",
    "游侠": "巡海游侠",
    "星核": "星核猎手",
    "猎手": "星核猎手",
    "梦境": "梦境交织",
}

ITEM_ALIASES: List[Tuple[str, Tuple[str, ...]]] = [
    ("折叠小刀", ("折叠小刀",)),
    ("小刀", ("折叠小刀",)),
    ("生命之花", ("生命之花",)),
    ("幸运星", ("幸运星",)),
    ("星星", ("幸运星",)),
    ("光能电池", ("光能电池",)),
    ("电池", ("光能电池",)),
    ("红蓝宝石", ("红钻", "蓝钻")),
    ("红钻", ("红钻",)),
    ("蓝钻", ("蓝钻",)),
    ("宝钻", ("红钻", "蓝钻")),
    ("反重力皮靴", ("反重力皮靴",)),
    ("三鞋", ("反重力皮靴",)),
    ("双鞋", ("反重力皮靴",)),
    ("鞋子", ("反重力皮靴",)),
    ("光速螺旋桨", ("光速螺旋桨",)),
    ("风扇", ("光速螺旋桨",)),
    ("物质分解液", ("物质分解液",)),
    ("奶瓶", ("物质分解液",)),
    ("幻造巨铠", ("幻造巨铠",)),
    ("反甲", ("幻造巨铠",)),
    ("火力风暴潮", ("火力风暴潮",)),
    ("火力风暴", ("火力风暴潮",)),
    ("永动机", ("永动机",)),
    ("反螺旋舞步", ("反螺旋舞步",)),
    ("螺旋鞋", ("反螺旋舞步",)),
    ("轮滑鞋", ("轮滑鞋",)),
]

STRATEGY_TYPOS: Dict[str, str] = {
    "变宝为废": "变废为宝",
    "边宝为废": "变废为宝",
    "光速提拨": "超光速提拔",
}

ACHIEVEMENT_FARM_KEYWORDS: Tuple[str, ...] = (
    "星琼",
    "星穹奖励",
    "逃课图鉴",
    "速刷羁绊",
    "解锁16羁绊",
    "解锁7羁绊",
    "17链路",
    "三星五费胡局",
    "三星翡翠",
    "两把拿完",
)

CN_NUM_MAP = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def norm_dot(text: str) -> str:
    return str(text or "").strip().replace("•", "·").replace("・", "·")


def is_achievement_farm(title: str, desc: str) -> bool:
    blob = f"{title} {desc}"
    return any(k in blob for k in ACHIEVEMENT_FARM_KEYWORDS)


def _dedup(seq: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in seq:
        s = norm_dot(x)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _load_canonical_sets() -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    chars_raw = json.loads((PROJECT_ROOT / "data" / "characters.json").read_text(encoding="utf-8"))
    roles: Set[str] = set()
    if isinstance(chars_raw, list):
        for c in chars_raw:
            if isinstance(c, dict) and c.get("name"):
                roles.add(norm_dot(c["name"]))
    elif isinstance(chars_raw, dict):
        roles.update(norm_dot(k) for k in chars_raw.keys())

    bonds_raw = json.loads((PROJECT_ROOT / "data" / "bonds.json").read_text(encoding="utf-8"))
    bonds: Set[str] = set()
    if isinstance(bonds_raw, dict) and "bonds" in bonds_raw:
        bonds_raw = bonds_raw["bonds"]
    if isinstance(bonds_raw, list):
        for b in bonds_raw:
            if isinstance(b, dict) and b.get("name"):
                bonds.add(str(b["name"]).strip())

    strat_raw = json.loads((PROJECT_ROOT / "data" / "investment_strategy_weights.json").read_text(encoding="utf-8"))
    strats: Set[str] = set((strat_raw.get("by_title") or {}).keys()) if isinstance(strat_raw, dict) else set()

    env_raw = json.loads((PROJECT_ROOT / "data" / "investment_environment_weights.json").read_text(encoding="utf-8"))
    envs: Set[str] = set((env_raw.get("by_title") or {}).keys()) if isinstance(env_raw, dict) else set()
    return roles, bonds, strats, envs


def _disambiguate_danheng(guide: GuideLineupRecord) -> Optional[str]:
    all_r = {norm_dot(r) for r in guide.roles}
    for st in (guide.early_stage, guide.mid_stage, guide.final_stage):
        if st:
            all_r.update(norm_dot(u.name) for u in list(st.front_roles) + list(st.back_roles))
    has_il = "丹恒·饮月" in all_r
    has_th = "丹恒·腾荒" in all_r
    if has_il and not has_th:
        return "丹恒·饮月"
    if has_th and not has_il:
        return "丹恒·腾荒"
    if has_il and has_th:
        return "丹恒·饮月"
    return None


def _extract_opening_transition_bonds(desc: str, canonical_bonds: Set[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not desc:
        return out
    # 聚焦包含过渡/开局/前期/打工的语句，避免把后期羁绊混进开局过渡
    early_sentences = [
        seg.strip()
        for seg in re.split(r"[。！？\n;；]", desc)
        if any(k in seg for k in ("过渡", "过度", "前期", "开局", "打工", "护航", "凑出", "开出", "1-1", "1-3"))
    ]
    text = " ".join(early_sentences) if early_sentences else ""
    if not text:
        return out

    # 匹配 "3dot" / "2仙舟" / "2列车" / "4车" / "三dot两仙舟" / "3持续伤害"
    bond_tokens = sorted(
        list(canonical_bonds) + list(BOND_ALIASES.keys()) + ["车"],
        key=lambda t: (-len(t), t),
    )
    pattern = re.compile(
        r"([1-9一二两三四五六七八九])\s*(" + "|".join(re.escape(t) for t in bond_tokens) + r")",
        flags=re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        raw_num = m.group(1)
        raw_bond = m.group(2)
        num = CN_NUM_MAP.get(raw_num, int(raw_num) if raw_num.isdigit() else 0)
        if num <= 0:
            continue
        if raw_bond == "车":
            canon = "开拓银轨"
        elif raw_bond in canonical_bonds:
            canon = raw_bond
        else:
            canon = BOND_ALIASES.get(raw_bond) or BOND_ALIASES.get(raw_bond.lower()) or ""
        if canon and canon in canonical_bonds:
            if canon not in out or num < out[canon]:
                out[canon] = num
    return out


def _extract_items(desc: str) -> List[str]:
    if not desc:
        return []
    found: List[str] = []
    # 忽略“从师”和“w反击”
    cleaned = desc.replace("w反击", "").replace("W反击", "").replace("从师", "")
    for token, targets in ITEM_ALIASES:
        if token in cleaned:
            found.extend(targets)
    # 特殊短语："找钻" / "多拿钻" / "多的钻" / "有花合"
    if re.search(r"(找钻|拿钻|多的钻|有钻)", cleaned):
        found.extend(["红钻", "蓝钻"])
    if "有花合" in cleaned or "找花" in cleaned:
        found.append("生命之花")
    if "加鞋" in cleaned or "有鞋" in cleaned:
        found.append("反重力皮靴")
    return _dedup(found)


def _extract_roles_from_early_text(
    desc: str,
    guide: GuideLineupRecord,
    canonical_roles: Set[str],
) -> Tuple[List[str], List[str]]:
    """保守提取开局硬性要求与推荐过渡角色（严格只走用户已确认别名表）。"""
    req: List[str] = []
    rec: List[str] = []
    if not desc:
        return req, rec

    def _find_roles_in_seg(seg: str) -> List[str]:
        hits: List[str] = []
        for k, vals in MULTI_ROLE_ALIASES.items():
            if k in seg:
                hits.extend(vals)
        # 确定性排序：同长度时按名称排序，避免 set 迭代顺序随 PYTHONHASHSEED 漂移。
        for alias, canon in sorted(ROLE_ALIASES.items(), key=lambda kv: (-len(kv[0]), kv[0])):
            if alias in seg and canon in canonical_roles:
                hits.append(canon)
        for canon in sorted(canonical_roles, key=lambda s: (-len(s), s)):
            if canon in seg:
                hits.append(canon)
        # Batch 2 新增别名（原 114 套正文均不含这些词，故原结果顺序不受影响）
        for alias, canon in sorted(ROLE_ALIASES_BATCH2.items(), key=lambda kv: (-len(kv[0]), kv[0])):
            if alias == "刀哥" and "火刀哥" in seg:
                continue
            if alias in seg and canon in canonical_roles:
                hits.append(canon)
        # 特殊单字仅在明确语境匹配（避免"敌人/无敌/蝴蝶"等误伤）
        if "搜2星海" in seg:
            hits.append("海瑟音")
        if "娜塔莎 椒" in seg or "海和椒丘" in seg:
            hits.append("椒丘")
        if "波奖励关" in seg or re.search(r"(?<![大巨])鲨(?!鱼)", seg):
            hits.append("波提欧")
        if re.search(r"(?<![万无克宿大强对天])敌(?![人方军我阵对意])", seg):
            hits.append("万敌")
        if re.search(r"(?<![遐瑕蝴])蝶", seg):
            hits.append("遐蝶")
        if "单写丹恒" not in seg and "丹恒" in seg and "丹恒·" not in seg:
            dh = _disambiguate_danheng(guide)
            if dh:
                hits.append(dh)
        if "知更鸟" in seg and "知更鸟·晴歌" not in seg and "知更鸟·晴歌" in canonical_roles:
            hits.append("知更鸟·晴歌")
        if re.search(r"(?:^|[，,、\s])猫(?:换|摇摆|前台|后台|[，,、\s]|$)", seg):
            hits.append("赛飞儿")
        return _dedup([h for h in hits if h in canonical_roles])

    for seg in re.split(r"[。！？\n;；]", desc):
        s = seg.strip()
        if not s:
            continue
        is_req_ctx = any(k in s for k in ("没有", "刚需", "必备", "玩不了", "才玩", "时游玩", "前期：需"))
        is_rec_ctx = any(k in s for k in ("过渡", "过度", "开局", "前期", "1-1", "1-3", "打工", "建议"))
        # Batch 2 补充的“非硬需”否定片段：均为“没有X就换/也没有/没拿到”等替换语气，
        # 且经核验在原 114 套 description 中出现 0 次，不会改变 Batch 1 的回填结果。
        if is_req_ctx and not any(
            k in s
            for k in (
                "不刚需",
                "无需",
                "不要",
                "没有也",
                "没有获得",
                "没有奶",
                "就换",
            )
        ):
            req.extend(_find_roles_in_seg(s))
        elif is_rec_ctx:
            rec.extend(_find_roles_in_seg(s))

    req = _dedup(req)
    rec = [r for r in _dedup(rec) if r not in req]
    return req, rec


def _extract_levels_and_stage(desc: str, title: str, draft_oc: Dict[str, Any]) -> Tuple[Optional[int], str, Optional[int], str]:
    blob = f"{title}\n{desc}"
    roll_level: Optional[int] = draft_oc.get("roll_level")
    roll_stage: str = str(draft_oc.get("roll_stage") or "").strip()
    target_level: Optional[int] = draft_oc.get("target_level")
    tempo_mode: str = str(draft_oc.get("tempo_mode") or "balanced").strip() or "balanced"

    # 1. 节点搜牌（如 1-3 搜牌、1-1 搜、1-6 搜、1-9 启动）
    if not roll_stage:
        m_stage = re.search(r"([1-3]-[1-9])\s*(?:需要|开始|最后一次[^，。]*?)?(?:搜|D|d|刷|启动|大搜|大d|大D)", desc)
        if m_stage:
            roll_stage = m_stage.group(1)

    # 2. 双分支搜牌等级 -> 取较低等级（用户拍板口径 #4）
    roll_candidates: List[int] = []
    if roll_level is not None:
        roll_candidates.append(int(roll_level))
    for m in re.finditer(r"([4-9四五六七八九])\s*(?:级|人口)(?:前|卡利息|停|左右|开始|慢)?\s*(?:大?[dD]|搜|刷|找|追)", blob):
        v = CN_NUM_MAP.get(m.group(1), int(m.group(1)) if m.group(1).isdigit() else 0)
        if 4 <= v <= 9:
            roll_candidates.append(v)
    if re.search(r"4级4/6经验", desc):
        roll_candidates.append(4)
    if roll_candidates:
        roll_level = min(roll_candidates)

    # 3. 目标等级 -> 双分支取较低等级（如 8或9级 -> 8，速通10/高难9 -> 9）
    target_candidates: List[int] = []
    if target_level is not None:
        target_candidates.append(int(target_level))
    # (?![dD]) 排除“直奔7dot / 上7DOT”这类羁绊数量误判（原 114 套正文无此形态）
    for m in re.finditer(r"(?:速升|直冲|升到|升|上|拉到?|奔)\s*([7-9七八九]|10)\s*(?:或|/|或者)?\s*([8-9八九]|10)?\s*(?:级|人口|本)?(?![dD])", blob):
        for grp in (m.group(1), m.group(2)):
            if not grp:
                continue
            v = CN_NUM_MAP.get(grp, int(grp) if grp.isdigit() else 0)
            if 7 <= v <= 10:
                target_candidates.append(v)
    if target_candidates:
        target_level = min(target_candidates)

    # 4. 统一 tempo_mode
    if tempo_mode == "balanced":
        if roll_level is not None and roll_level <= 5:
            tempo_mode = "slow_roll_5"
        elif roll_level == 6:
            tempo_mode = "slow_roll_6"
        elif roll_level == 7:
            tempo_mode = "slow_roll_7"
        elif target_level is not None and target_level >= 9:
            tempo_mode = "fast_9"
        elif target_level == 8:
            tempo_mode = "fast_8"

    return roll_level, roll_stage, target_level, tempo_mode


def _resolve_trial_friendly(title: str, desc: str, draft_val: bool) -> bool:
    blob = f"{title}\n{desc}"
    # 明确写全试用/试用可玩 -> True
    if any(k in blob for k in ("全试用可玩", "试用可玩", "0命也能玩", "试用则建议")):
        return True
    # 明确硬性刚需奇缘星魂 / 自有特定配置 -> False（“最好/有配置够用”保持 True 交给用户配置偏好）
    hard_non_trial = (
        "刚需龙丹额外星魂",
        "需要点出奇缘星魂",
        "局外点出景元奇缘星魂",
        "EX黄泉",
        "没有EX景元",
        "自有刃带三星记忆光锥",
    )
    if any(k in blob for k in hard_non_trial):
        return False
    if "奇缘星魂" in title and "没有奇缘星魂" not in desc:
        return False
    return bool(draft_val)


def _normalize_guide_roles(guide: GuideLineupRecord) -> None:
    guide.roles = _dedup([norm_dot(r) for r in guide.roles])
    guide.main_carries = _dedup([norm_dot(r) for r in guide.main_carries])
    for st in (guide.early_stage, guide.mid_stage, guide.final_stage):
        if st is None:
            continue
        for u in list(st.front_roles) + list(st.back_roles):
            u.name = norm_dot(u.name)
    if hasattr(guide, "core_equipments") and isinstance(guide.core_equipments, dict):
        guide.core_equipments = {norm_dot(k): v for k, v in guide.core_equipments.items()}
    if hasattr(guide, "role_halos") and isinstance(guide.role_halos, dict):
        guide.role_halos = {norm_dot(k): v for k, v in guide.role_halos.items()}


def main() -> int:
    if not ORIG_PATH.is_file() or not DRAFT_PATH.is_file():
        print("ERROR: missing official_curated_lineups.jsonl or opening_conditions_cleaned_draft.jsonl")
        return 1

    canonical_roles, canonical_bonds, canonical_strats, canonical_envs = _load_canonical_sets()
    batch2_ids: Set[str] = set()
    if BATCH2_IDS_PATH.is_file():
        batch2_ids = {str(x) for x in json.loads(BATCH2_IDS_PATH.read_text(encoding="utf-8"))}
    else:
        print("WARN: missing opening_conditions_batch2_ids.json; Batch 2 guard disabled")
    guides = load_lineup_records_jsonl(ORIG_PATH)
    draft_map: Dict[str, Dict[str, Any]] = {}
    for line in DRAFT_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            draft_map[str(obj.get("post_id") or "")] = obj

    shutil.copy2(ORIG_PATH, BACKUP_PATH)

    stats = {
        "total": len(guides),
        "achievement_farm_cleared": 0,
        "with_transition_bonds": 0,
        "with_opening_roles": 0,
        "with_items": 0,
        "with_roll_level": 0,
        "with_roll_stage": 0,
        "with_target_level": 0,
        "non_trial_hard": 0,
        "requires_emblem": 0,
    }

    for g in guides:
        _normalize_guide_roles(g)
        draft_entry = draft_map.get(g.post_id, {})
        draft_oc = dict(draft_entry.get("opening_conditions") or {})
        desc = str(g.description or "")
        title = str(g.title or "")

        # 规则 #5：三星五费胡局 / 速刷羁绊星琼图鉴攻略 -> 开局条件保持空值
        if is_achievement_farm(title, desc):
            g.opening_conditions = OpeningConditionSpec(
                summary_condition="三星五费胡局/速刷羁绊图鉴攻略（常规通关决策忽略开局条件）"
            )
            stats["achievement_farm_cleared"] += 1
            continue

        # 合并策略错别字修复
        desc_fixed = desc
        for typo, canon in STRATEGY_TYPOS.items():
            desc_fixed = desc_fixed.replace(typo, canon)

        # 1. 角色
        is_batch2 = g.post_id in batch2_ids
        req_roles = _dedup([ROLE_ALIASES.get(r, norm_dot(r)) for r in (draft_oc.get("required_opening_roles") or [])])
        rec_roles = _dedup([ROLE_ALIASES.get(r, norm_dot(r)) for r in (draft_oc.get("recommended_opening_roles") or [])])
        ex_req, ex_rec = _extract_roles_from_early_text(desc_fixed, g, canonical_roles)
        if is_batch2:
            # Batch 2 护栏：硬性开局角色只认语义草稿，禁止正则从否定/替换句二次推断。
            ex_req = []
        req_roles = _dedup([r for r in req_roles + ex_req if r in canonical_roles])
        rec_roles = _dedup([r for r in rec_roles + ex_rec if r in canonical_roles and r not in req_roles])

        # 2. 过渡羁绊（Batch 2 同样以草稿为准，避免把「6千星商会」等终局羁绊当成过渡）
        trans_bonds: Dict[str, int] = dict(draft_oc.get("opening_transition_bonds") or {})
        if not is_batch2:
            for b, cnt in _extract_opening_transition_bonds(desc_fixed, canonical_bonds).items():
                if b not in trans_bonds or cnt < trans_bonds[b]:
                    trans_bonds[b] = cnt
        trans_bonds = {k: int(v) for k, v in trans_bonds.items() if k in canonical_bonds and int(v) > 0}

        # 3. 投资环境 & 策略（结合攻略结构化字段 + 文本修复）
        #    严格只保留 71 个标准投资环境 / 304 个标准策略名，剔除攻略结构化字段里混入的
        #    词条（永久创伤/忍无可忍…）等非标准名，避免污染开局条件。
        env_index = {norm_dot(e): e for e in canonical_envs}
        strat_index = {norm_dot(s): s for s in canonical_strats}
        fav_envs = list(draft_oc.get("favorable_environments") or []) + list(g.recommended_environments or [])
        for env_name in sorted(canonical_envs):
            if env_name in desc_fixed:
                fav_envs.append(env_name)
        fav_envs = _dedup([env_index[norm_dot(x)] for x in fav_envs if norm_dot(x) in env_index])

        fav_strats = list(draft_oc.get("favorable_strategies") or []) + list(g.preferred_strategies or [])
        for st_name in sorted(canonical_strats):
            if st_name in desc_fixed:
                fav_strats.append(st_name)
        fav_strats = _dedup([strat_index[norm_dot(x)] for x in fav_strats if norm_dot(x) in strat_index])

        # 4. 开局关键散件/成装
        items = _dedup(list(draft_oc.get("key_starting_items") or []) + _extract_items(desc_fixed))

        # 5. 搜牌等级/节点/目标等级/节奏（双分支取较低）
        roll_level, roll_stage, target_level, tempo_mode = _extract_levels_and_stage(desc_fixed, title, draft_oc)

        # 6. 试用友好与星徽要求
        trial_friendly = _resolve_trial_friendly(title, desc_fixed, bool(draft_oc.get("trial_friendly", True)))
        requires_emblem = bool(draft_oc.get("requires_emblem", False))
        if not requires_emblem:
            if re.search(r"(刚需|必须有|只能).*?(星徽|星辉|梦转|梦境转|连击转|反击转|追击转|击破转)", desc_fixed):
                if not re.search(r"不刚需.*?(星徽|星辉|梦转|梦境转|连击转|反击转|追击转|击破转)", desc_fixed):
                    requires_emblem = True

        allow_lose = bool(draft_oc.get("allow_lose_streak", False)) or any(
            k in desc_fixed for k in ("连败", "卖血", "掉血")
        )

        summary = str(draft_oc.get("summary_condition") or "").strip()
        if not summary and desc_fixed:
            summary = desc_fixed.splitlines()[0].strip()[:120]

        g.opening_conditions = OpeningConditionSpec(
            required_opening_roles=req_roles,
            recommended_opening_roles=rec_roles,
            opening_transition_bonds=trans_bonds,
            favorable_environments=fav_envs,
            favorable_strategies=fav_strats,
            key_starting_items=items,
            roll_level=roll_level,
            roll_stage=roll_stage,
            target_level=target_level,
            tempo_mode=tempo_mode,
            allow_lose_streak=allow_lose,
            trial_friendly=trial_friendly,
            requires_emblem=requires_emblem,
            summary_condition=summary,
        )

        if trans_bonds:
            stats["with_transition_bonds"] += 1
        if req_roles or rec_roles:
            stats["with_opening_roles"] += 1
        if items:
            stats["with_items"] += 1
        if roll_level is not None:
            stats["with_roll_level"] += 1
        if roll_stage:
            stats["with_roll_stage"] += 1
        if target_level is not None:
            stats["with_target_level"] += 1
        if not trial_friendly:
            stats["non_trial_hard"] += 1
        if requires_emblem:
            stats["requires_emblem"] += 1

    save_lineup_records_jsonl(guides, ORIG_PATH)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
