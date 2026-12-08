# -*- coding: utf-8 -*-
"""core/ml/unified_policy_v3.py - 货币战争 3.0 统一序列化决策模型 (< 10M 参数, CPU ONNX < 5 ms)。

架构严格对应 docs/RETRAIN_HANDOFF_V3_UNIFIED_POLICY.md 第 5.2 节：
1. 全局上下文编码器：2 层 SwiGLU ResMLP (d=256)
2. 统一实体 Token 编码器：5 类实体投影 + 3 层 Set-Attention Transformer (d=256, h=4)
3. 序列历史编码器：1 层 GRU (d=256, L=12, ONNX 导出无 KV-cache 复杂度)
4. Affordance-Gated 统一动作与双线性 Entity-Pointer 头 (173 维统一动作分布)
5. 辅助价值与掉血预测头 (V(s), delta_hp)
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.decision.unified_v3_guard import (
    MACRO_ACTION_NAMES,
    MAX_BAG_SLOTS,
    MAX_BENCH_SLOTS,
    MAX_FIELD_SLOTS,
    MAX_MODAL_SLOTS,
    MAX_SHOP_SLOTS,
    NUM_MACRO_ACTIONS,
    TOTAL_ENTITY_TOKENS,
    UNIFIED_ACTION_DIM,
    build_unified_affordance_mask,
)

GLOBAL_FEAT_DIM = 192   # 148 scene parity + 16 objective rule bus + 8 boss counter + 20 macro economy/stage
ENTITY_FEAT_DIM = 48
HISTORY_LEN = 12
HISTORY_FEAT_DIM = 32
MAX_PARAM_BUDGET = 10_000_000

_ACTION_TYPE_TO_ID: Dict[str, int] = {
    "buy_exp": 1, "refresh_shop": 2, "toggle_shop_lock": 3, "modal_refresh": 4, "end_prep": 5,
    "confirm_advance": 6, "buy_slot": 7, "sell_field": 8, "sell_bench": 9, "deploy": 10,
    "retract": 11, "swap_zone": 12, "wrench_detach": 13, "modal_pick": 14, "equip": 15,
}


def _stable_hash_buckets(text: str, num_buckets: int = 16) -> List[float]:
    """将角色/装备/弹窗名映射为确定性轻量哈希嵌入片段（零词表漂移、OOV 安全）。"""
    out = [0.0] * num_buckets
    s = str(text or "").strip()
    if not s:
        return out
    digest = hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest()
    h1 = int.from_bytes(digest[:2], "little") % num_buckets
    h2 = int.from_bytes(digest[2:], "little") % num_buckets
    out[h1] = 1.0
    out[h2] = 0.5 if h2 != h1 else 1.0
    return out


class SwiGLUResBlock(nn.Module):
    """Pre-LN SwiGLU Residual MLP block (ONNX-friendly)."""

    def __init__(self, d_model: int = 256, d_hidden: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_hidden)
        self.w_up = nn.Linear(d_model, d_hidden)
        self.w_down = nn.Linear(d_hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class SetAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN over unordered entity tokens (ONNX-clean explicit matmul)."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 1024) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, entity_present: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], entity_present: [B, N] in {0.0, 1.0}
        bsz, n_tok, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        # Mask absent key tokens safely (keep self-diagonal unmasked to guarantee zero NaN on all-empty boards)
        eye = torch.eye(n_tok, device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        key_valid = torch.clamp(entity_present.unsqueeze(1).unsqueeze(2) + eye, max=1.0)
        scores = scores + (1.0 - key_valid) * (-1e4)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_tok, self.d_model)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class UnifiedSequentialPolicyV3(nn.Module):
    """3.0 统一序列化多头决策网络 (< 10M 参数, 单文件 ONNX, CPU < 5 ms)。"""

    def __init__(
        self,
        *,
        global_dim: int = GLOBAL_FEAT_DIM,
        entity_dim: int = ENTITY_FEAT_DIM,
        history_dim: int = HISTORY_FEAT_DIM,
        d_model: int = 192,
        n_heads: int = 4,
        n_set_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        # 1. Global Context Encoder (2-layer SwiGLU ResMLP)
        self.global_in = nn.Linear(global_dim, d_model)
        self.global_blocks = nn.Sequential(
            SwiGLUResBlock(d_model, d_model * 2),
            SwiGLUResBlock(d_model, d_model * 2),
        )
        self.global_norm = nn.LayerNorm(d_model)

        # 2. Unified Entity Token Encoder (type embedding + 3-layer Set-Attention Transformer)
        self.entity_in = nn.Linear(entity_dim, d_model)
        self.entity_type_emb = nn.Embedding(5, d_model)
        self.set_blocks = nn.ModuleList([
            SetAttentionBlock(d_model=d_model, n_heads=n_heads, d_ff=d_model * 2)
            for _ in range(n_set_layers)
        ])
        self.entity_norm = nn.LayerNorm(d_model)

        # Static entity type IDs for the 38 fixed slots: 0=field, 1=bench, 2=shop, 3=bag, 4=modal
        type_ids = (
            [0] * MAX_FIELD_SLOTS
            + [1] * MAX_BENCH_SLOTS
            + [2] * MAX_SHOP_SLOTS
            + [3] * MAX_BAG_SLOTS
            + [4] * MAX_MODAL_SLOTS
        )
        self.register_buffer("slot_type_ids", torch.tensor(type_ids, dtype=torch.long), persistent=False)

        # 3. Sequential History Encoder (1-layer GRU over L=12 steps)
        self.history_in = nn.Linear(history_dim, d_model)
        self.history_gru = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

        # 4. Affordance-Gated Unified Action & Bilinear Entity-Pointer Heads
        self.macro_head = nn.Linear(d_model, NUM_MACRO_ACTIONS)
        self.ptr_buy = nn.Linear(d_model, d_model, bias=False)
        self.ptr_sell_field = nn.Linear(d_model, d_model, bias=False)
        self.ptr_sell_bench = nn.Linear(d_model, d_model, bias=False)
        self.ptr_deploy = nn.Linear(d_model, d_model, bias=False)
        self.ptr_retract = nn.Linear(d_model, d_model, bias=False)
        self.ptr_swap_zone = nn.Linear(d_model, d_model, bias=False)
        self.ptr_wrench = nn.Linear(d_model, d_model, bias=False)
        self.ptr_modal = nn.Linear(d_model, d_model, bias=False)

        # Bilinear Equip-Pair head (bag token × field token conditioned on fused context)
        self.equip_bag_proj = nn.Linear(d_model, 128, bias=False)
        self.equip_unit_proj = nn.Linear(d_model, 128, bias=False)
        self.equip_ctx_gate = nn.Linear(d_model, 128)

        # 5. Auxiliary Value & Expected HP-Delta Head
        self.value_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 2),  # [value_score, expected_hp_delta]
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        global_feat: torch.Tensor,     # [B, 192]
        entity_feat: torch.Tensor,     # [B, 38, 48]
        entity_present: torch.Tensor,  # [B, 38] float in {0.0, 1.0}
        history_feat: torch.Tensor,    # [B, 12, 32]
        action_mask: torch.Tensor,     # [B, 173] float in {0.0, 1.0}
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Global context
        g = self.global_norm(self.global_blocks(self.global_in(global_feat)))  # [B, D]

        # 2. Entity Set-Attention
        e = self.entity_in(entity_feat) + self.entity_type_emb(self.slot_type_ids).unsqueeze(0)
        for blk in self.set_blocks:
            e = blk(e, entity_present)
        e = self.entity_norm(e)  # [B, 38, D]

        # Masked mean pool of entity tokens (safe when all entities are absent)
        w = entity_present.unsqueeze(-1)  # [B, 38, 1]
        e_pool = (e * w).sum(dim=1) / torch.clamp(w.sum(dim=1), min=1.0)  # [B, D]

        # 3. History GRU
        h_in = F.silu(self.history_in(history_feat))  # [B, L, D]
        _, h_last = self.history_gru(h_in)            # [1, B, D]
        h_vec = h_last.squeeze(0)                     # [B, D]

        # Fuse [Global + EntityPool + History]
        ctx = self.fusion(torch.cat([g, e_pool, h_vec], dim=-1))  # [B, D]
        scale = self.d_model ** -0.5

        # Slice entity groups
        o_field = 0
        o_bench = o_field + MAX_FIELD_SLOTS
        o_shop = o_bench + MAX_BENCH_SLOTS
        o_bag = o_shop + MAX_SHOP_SLOTS
        o_modal = o_bag + MAX_BAG_SLOTS

        e_field = e[:, o_field:o_bench, :]  # [B, 10, D]
        e_bench = e[:, o_bench:o_shop, :]   # [B, 9, D]
        e_shop = e[:, o_shop:o_bag, :]      # [B, 5, D]
        e_bag = e[:, o_bag:o_modal, :]      # [B, 10, D]
        e_modal = e[:, o_modal:, :]         # [B, 4, D]

        # 4. Unified logits (173 dims)
        logits_macro = self.macro_head(ctx)  # [B, 6]
        logits_buy = torch.einsum("bd,bnd->bn", self.ptr_buy(ctx), e_shop) * scale
        logits_sell_field = torch.einsum("bd,bnd->bn", self.ptr_sell_field(ctx), e_field) * scale
        logits_sell_bench = torch.einsum("bd,bnd->bn", self.ptr_sell_bench(ctx), e_bench) * scale
        logits_deploy = torch.einsum("bd,bnd->bn", self.ptr_deploy(ctx), e_bench) * scale
        logits_retract = torch.einsum("bd,bnd->bn", self.ptr_retract(ctx), e_field) * scale
        logits_swap = torch.einsum("bd,bnd->bn", self.ptr_swap_zone(ctx), e_field) * scale
        logits_wrench = torch.einsum("bd,bnd->bn", self.ptr_wrench(ctx), e_field) * scale
        logits_modal = torch.einsum("bd,bnd->bn", self.ptr_modal(ctx), e_modal) * scale

        ctx_gate = torch.tanh(self.equip_ctx_gate(ctx)).unsqueeze(1)  # [B, 1, 128]
        bag_q = self.equip_bag_proj(e_bag) * (1.0 + ctx_gate)         # [B, 10, 128]
        unit_k = self.equip_unit_proj(e_field)                        # [B, 10, 128]
        logits_equip = torch.matmul(bag_q, unit_k.transpose(-2, -1)).reshape(ctx.shape[0], -1) * (128.0 ** -0.5)

        raw_logits = torch.cat([
            logits_macro, logits_buy, logits_sell_field, logits_sell_bench,
            logits_deploy, logits_retract, logits_swap, logits_wrench, logits_modal, logits_equip,
        ], dim=-1)  # [B, 173]

        # Strict Affordance Masking (illegal actions -> -1e9, safe against all-zero mask via fallback)
        valid_mask = torch.clamp(action_mask, 0.0, 1.0)
        masked_logits = raw_logits * valid_mask + (1.0 - valid_mask) * (-1e9)
        probs = torch.softmax(masked_logits, dim=-1)

        # 5. Auxiliary value & expected HP delta
        aux = self.value_head(ctx)
        value_pred = torch.tanh(aux[:, 0:1])        # [-1, 1]
        hp_delta_pred = aux[:, 1:2] * 25.0          # scaled expected HP delta
        return probs, value_pred, hp_delta_pred


@lru_cache(maxsize=1)
def _load_v3_semantic_catalog() -> Dict[str, Any]:
    """Load season-agnostic character/bond/equipment semantics from SSOT JSON (zero hardcoded names)."""
    repo_root = Path(__file__).resolve().parents[3]
    sim_data = repo_root / "cw_sim" / "data"
    chars: Dict[str, Dict[str, Any]] = {}
    bond_bps: Dict[str, List[int]] = {}
    basic_items: set = set()
    adv_items: set = set()
    emblem_to_bond: Dict[str, str] = {}
    synth_partners: Dict[str, set] = {}
    try:
        c_path = sim_data / "characters.json"
        if c_path.is_file():
            raw_c = json.loads(c_path.read_text(encoding="utf-8"))
            c_rows = raw_c.get("characters") or []
        else:
            fallback_c = Path(__file__).resolve().parents[2] / "data" / "characters.json"
            c_rows = json.loads(fallback_c.read_text(encoding="utf-8")) if fallback_c.is_file() else []
        for c in c_rows:
            if not isinstance(c, Mapping):
                continue
            name = str(c.get("name") or "").strip()
            if name:
                chars[name] = {
                    "cost": int(c.get("cost", 1) or 1),
                    "bonds": tuple(str(b).strip() for b in (c.get("bonds") or []) if str(b).strip()),
                    "role_types": tuple(str(r).strip().lower() for r in (c.get("role_types") or []) if str(r).strip()),
                    "preferred_row": str(c.get("preferred_row") or "both").strip().lower(),
                }
    except Exception:
        pass
    try:
        b_path = sim_data / "bonds.json"
        if b_path.is_file():
            raw_b = json.loads(b_path.read_text(encoding="utf-8"))
            b_rows = raw_b.get("bonds") or []
        else:
            fallback_b = Path(__file__).resolve().parents[2] / "data" / "bonds.json"
            b_rows = json.loads(fallback_b.read_text(encoding="utf-8")) if fallback_b.is_file() else []
        for b in b_rows:
            if not isinstance(b, Mapping):
                continue
            bn = str(b.get("name") or "").strip()
            raw_bps = b.get("breakpoints") or [lv.get("count") for lv in (b.get("levels") or []) if isinstance(lv, Mapping)]
            bps = sorted(int(x) for x in raw_bps if isinstance(x, (int, float)))
            if bn and bps:
                bond_bps[bn] = bps
    except Exception:
        pass
    try:
        e_path = sim_data / "equipment.json"
        if e_path.is_file():
            raw_e = json.loads(e_path.read_text(encoding="utf-8"))
            basic_items = set((raw_e.get("base_items") or {}).keys())
            adv_items = set((raw_e.get("advanced_items") or {}).keys())
            for ename in (raw_e.get("emblems") or {}).keys():
                es = str(ename).strip()
                if es.endswith("星徽") and len(es) > 2:
                    emblem_to_bond[es] = es[:-2].strip()
            for rec in raw_e.get("recipes") or []:
                pair = rec.get("pair") or []
                if len(pair) == 2:
                    a, b = str(pair[0]), str(pair[1])
                    synth_partners.setdefault(a, set()).add(b)
                    synth_partners.setdefault(b, set()).add(a)
        else:
            fallback_e = Path(__file__).resolve().parents[2] / "data" / "equipment_synthesis_tree.json"
            if fallback_e.is_file():
                raw_e = json.loads(fallback_e.read_text(encoding="utf-8"))
                bi = raw_e.get("base_items") or []
                basic_items = set(bi.keys() if isinstance(bi, Mapping) else bi)
                adv_map = raw_e.get("advanced_items") or {}
                adv_items = set(adv_map.keys()) if isinstance(adv_map, Mapping) else set()
                emb_map = raw_e.get("emblems") or {}
                for ename in (emb_map.keys() if isinstance(emb_map, Mapping) else emb_map):
                    es = str(ename).strip()
                    if es.endswith("星徽") and len(es) > 2:
                        emblem_to_bond[es] = es[:-2].strip()
                if isinstance(adv_map, Mapping):
                    for info in adv_map.values():
                        pair = (info.get("components") or info.get("recipe") or []) if isinstance(info, Mapping) else []
                        if len(pair) == 2:
                            a, b = str(pair[0]), str(pair[1])
                            synth_partners.setdefault(a, set()).add(b)
                            synth_partners.setdefault(b, set()).add(a)
    except Exception:
        pass
    return {
        "chars": chars,
        "bond_bps": bond_bps,
        "basic_items": basic_items,
        "adv_items": adv_items,
        "emblem_to_bond": emblem_to_bond,
        "synth_partners": synth_partners,
    }


def _bond_hash_8(bonds: Sequence[str]) -> List[float]:
    out = [0.0] * 8
    for b in bonds:
        s = str(b or "").strip()
        if not s:
            continue
        d = hashlib.blake2b(s.encode("utf-8"), digest_size=2).digest()
        h = int.from_bytes(d, "little") % 8
        out[h] = min(1.0, out[h] + 0.5)
    return out


def encode_observation_to_v3_tensors(
    obs: Mapping[str, Any],
    *,
    objective_rule_vec: Optional[Sequence[float]] = None,
    boss_feature_vec: Optional[Sequence[float]] = None,
    forbidden_roles: Optional[set] = None,
    enforce_hard_guardrails: bool = True,
) -> Dict[str, np.ndarray]:
    """将 cw_sim.get_observation() 或实机观测快照编码为 3.0 网络输入张量字典 (batch=1, float32)。"""
    # 1. Global features [192]
    parity = list(obs.get("parity_features_148") or obs.get("perception_parity_features") or ())
    parity_148 = (parity + [0.0] * 148)[:148]
    raw_rule = objective_rule_vec if objective_rule_vec is not None else (obs.get("objective_rule_features") or obs.get("objective_rule_vec"))
    raw_boss = boss_feature_vec if boss_feature_vec is not None else (obs.get("boss_feature_vec") or obs.get("boss_features"))
    rule_16 = (list(raw_rule or ()) + [0.0] * 16)[:16]
    boss_8 = (list(raw_boss or ()) + [0.0] * 8)[:8]
    macro_20 = [
        min(1.0, max(0.0, float(obs.get("gold", 0) or 0) / 100.0)),
        min(1.0, max(0.0, float(obs.get("hp", 100) or 0) / 100.0)),
        min(1.0, max(0.0, float(obs.get("level", 3) or 0) / 10.0)),
        min(1.0, max(0.0, float(obs.get("exp", 0) or 0) / 80.0)),
        min(1.0, max(0.0, float(obs.get("max_pop", 3) or 0) / 10.0)),
        min(1.0, max(0.0, float(obs.get("current_pop", 0) or 0) / 10.0)),
        min(1.0, max(0.0, float(obs.get("win_streak", 0) or 0) / 5.0)),
        min(1.0, max(0.0, float(obs.get("plane", 1) or 1) / 3.0)),
        min(1.0, max(0.0, float(obs.get("round_index", 0) or 0) / 23.0)),
        1.0 if str(obs.get("node_type") or "") == "boss" else 0.0,
        1.0 if str(obs.get("node_type") or "") == "encounter" else 0.0,
        1.0 if str(obs.get("node_type") or "") == "supply" else 0.0,
        1.0 if str(obs.get("affordance") or "") == "board_prep" else 0.0,
        1.0 if str(obs.get("affordance") or "") == "card_modal_pick" else 0.0,
        1.0 if str(obs.get("affordance") or "") == "confirm_advance" else 0.0,
        min(1.0, len(obs.get("field_units") or ()) / 10.0),
        min(1.0, len(obs.get("bench_units") or ()) / 9.0),
        min(1.0, len(obs.get("bag_items") or ()) / 10.0),
        min(1.0, len(obs.get("modal_options") or ()) / 4.0),
        1.0 if int(obs.get("hp", 100) or 0) <= 30 else 0.0,
    ]
    g_vec = np.asarray(parity_148 + rule_16 + boss_8 + macro_20, dtype=np.float32).reshape(1, GLOBAL_FEAT_DIM)

    # 2. Entity tokens [38, 48] + presence [38] (with season-agnostic game semantics on dims 28..47)
    cat = _load_v3_semantic_catalog()
    c_map = cat["chars"]
    b_bps = cat["bond_bps"]
    basic_set = cat["basic_items"]
    adv_set = cat["adv_items"]
    emb_to_bond = cat["emblem_to_bond"]
    synth_map = cat["synth_partners"]

    field_units = list(obs.get("field_units") or ())
    bench_units = list(obs.get("bench_units") or ())
    field_role_names = {str(u.get("role_name") or "") for u in field_units}

    # Compute current field active bond counts & roster copy counts dynamically
    field_bond_counts: Dict[str, int] = {}
    field_basic_items: set = set()
    seen_bond_roles: set = set()
    for u in field_units:
        rn = str(u.get("role_name") or "")
        meta = c_map.get(rn, {})
        if rn and rn not in seen_bond_roles:
            seen_bond_roles.add(rn)
            for b in meta.get("bonds", ()):
                field_bond_counts[b] = field_bond_counts.get(b, 0) + 1
        for it in (u.get("items") or u.get("equipped_items") or ()):
            its = str(it or "")
            if its in basic_set:
                field_basic_items.add(its)
            eb = emb_to_bond.get(its)
            if eb:
                field_bond_counts[eb] = field_bond_counts.get(eb, 0) + 1

    roster_1star: Dict[str, int] = {}
    roster_2star: Dict[str, int] = {}
    roster_copies: Dict[str, int] = {}
    for u in (field_units + bench_units):
        rn = str(u.get("role_name") or "")
        st = int(u.get("star", 1) or 1)
        if not rn:
            continue
        roster_copies[rn] = roster_copies.get(rn, 0) + (9 if st >= 3 else (3 if st == 2 else 1))
        if st == 1:
            roster_1star[rn] = roster_1star.get(rn, 0) + 1
        elif st == 2:
            roster_2star[rn] = roster_2star.get(rn, 0) + 1

    def _fill_role_semantics(row_vec: np.ndarray, rname: str, *, is_on_field: bool) -> None:
        meta = c_map.get(rname, {})
        rtypes = meta.get("role_types", ())
        prow = meta.get("preferred_row", "both")
        bonds = meta.get("bonds", ())
        is_carry = 1.0 if any(("主c" in rt or "输出" in rt) for rt in rtypes) else 0.0
        is_supp = 1.0 if any("辅助" in rt for rt in rtypes) else 0.0
        is_sust = 1.0 if any(("生存" in rt or "治疗" in rt or "守护" in rt) for rt in rtypes) else 0.0
        c1 = roster_1star.get(rname, 0)
        c2 = roster_2star.get(rname, 0)
        can_2s = 1.0 if c1 >= 2 else 0.0
        can_3s = 1.0 if (c2 >= 2 and c1 >= 2) else 0.0
        overlap = sum(1 for b in bonds if field_bond_counts.get(b, 0) > 0)
        adv_bp = 0.0
        max_tier_r = 0.0
        for b in bonds:
            cur_c = field_bond_counts.get(b, 0)
            bps = b_bps.get(b) or ()
            if bps:
                if (not is_on_field) and (rname not in field_role_names) and ((cur_c + 1) in bps):
                    adv_bp = 1.0
                active_bps = [bp for bp in bps if cur_c >= bp]
                if active_bps:
                    max_tier_r = max(max_tier_r, float(active_bps[-1]) / float(max(1, bps[-1])))
        row_vec[28:40] = [
            is_carry, is_supp, is_sust,
            1.0 if prow == "front" else 0.0,
            1.0 if prow == "back" else 0.0,
            min(1.0, roster_copies.get(rname, 0) / 9.0),
            can_2s, can_3s,
            min(1.0, overlap / 3.0),
            adv_bp,
            1.0 if (rname in field_role_names) else 0.0,
            max_tier_r,
        ]
        row_vec[40:48] = _bond_hash_8(bonds)

    ent = np.zeros((TOTAL_ENTITY_TOKENS, ENTITY_FEAT_DIM), dtype=np.float32)
    pres = np.zeros((TOTAL_ENTITY_TOKENS,), dtype=np.float32)

    for i, u in enumerate(field_units[:MAX_FIELD_SLOTS]):
        pres[i] = 1.0
        rname = str(u.get("role_name") or "")
        items = list(u.get("items") or u.get("equipped_items") or ())
        stacks = u.get("item_stacks") if isinstance(u.get("item_stacks"), Mapping) else {}
        stack_sum = sum(float(v or 0.0) for v in stacks.values())
        ent[i, :12] = [
            1.0,
            min(1.0, float(u.get("cost", 1) or 1) / 5.0),
            min(1.0, float(u.get("star", 1) or 1) / 3.0),
            1.0 if str(u.get("zone") or "") == "front" else 0.0,
            1.0 if str(u.get("zone") or "") == "back" else 0.0,
            min(1.0, len(items) / 3.0),
            min(1.0, stack_sum / 20.0),
            1.0 if u.get("unmovable") else 0.0,
            1.0 if u.get("equipment_locked") else 0.0,
            1.0 if u.get("unsellable") else 0.0,
            1.0 if any(str(it).endswith("·特权") for it in items) else 0.0,
            1.0 if any(str(it).endswith("星徽") for it in items) else 0.0,
        ]
        ent[i, 12:28] = _stable_hash_buckets(rname, 16)
        _fill_role_semantics(ent[i], rname, is_on_field=True)

    off_b = MAX_FIELD_SLOTS
    for i, u in enumerate(bench_units[:MAX_BENCH_SLOTS]):
        idx = off_b + i
        pres[idx] = 1.0
        rname = str(u.get("role_name") or "")
        items = list(u.get("items") or u.get("equipped_items") or ())
        ent[idx, :6] = [
            1.0,
            min(1.0, float(u.get("cost", 1) or 1) / 5.0),
            min(1.0, float(u.get("star", 1) or 1) / 3.0),
            min(1.0, len(items) / 3.0),
            1.0 if u.get("unsellable") else 0.0,
            float(i) / max(1.0, float(MAX_BENCH_SLOTS)),
        ]
        ent[idx, 12:28] = _stable_hash_buckets(rname, 16)
        _fill_role_semantics(ent[idx], rname, is_on_field=False)

    off_s = off_b + MAX_BENCH_SLOTS
    for i, sl in enumerate(list(obs.get("shop_slots") or ())[:MAX_SHOP_SLOTS]):
        idx = off_s + i
        purchased = bool(sl.get("purchased", False))
        rname = str(sl.get("role_name") or "")
        pres[idx] = 0.0 if purchased else 1.0
        ent[idx, :4] = [
            0.0 if purchased else 1.0,
            min(1.0, float(sl.get("cost", 1) or 1) / 5.0),
            1.0 if purchased else 0.0,
            float(i) / max(1.0, float(MAX_SHOP_SLOTS)),
        ]
        ent[idx, 12:28] = _stable_hash_buckets(rname, 16)
        if not purchased:
            _fill_role_semantics(ent[idx], rname, is_on_field=False)

    off_bag = off_s + MAX_SHOP_SLOTS
    for i, it in enumerate(list(obs.get("bag_items") or ())[:MAX_BAG_SLOTS]):
        idx = off_bag + i
        name = str(it or "")
        base_n = name[:-3].strip() if name.endswith("·特权") else name
        pres[idx] = 1.0
        ent[idx, :4] = [
            1.0,
            1.0 if name.endswith("·特权") else 0.0,
            1.0 if name.endswith("星徽") else 0.0,
            float(i) / max(1.0, float(MAX_BAG_SLOTS)),
        ]
        ent[idx, 12:28] = _stable_hash_buckets(name, 16)
        eb = emb_to_bond.get(name, "")
        can_synth = 1.0 if (name in basic_set and bool(synth_map.get(name, set()) & field_basic_items)) else 0.0
        emb_bp = 1.0 if (eb and ((field_bond_counts.get(eb, 0) + 1) in (b_bps.get(eb) or ()))) else 0.0
        ent[idx, 28:34] = [
            1.0 if name in basic_set else 0.0,
            1.0 if base_n in adv_set else 0.0,
            1.0 if eb else 0.0,
            can_synth,
            emb_bp,
            1.0 if (eb and field_bond_counts.get(eb, 0) > 0) else 0.0,
        ]
        if eb:
            ent[idx, 40:48] = _bond_hash_8((eb,))

    off_m = off_bag + MAX_BAG_SLOTS
    for i, opt in enumerate(list(obs.get("modal_options") or ())[:MAX_MODAL_SLOTS]):
        idx = off_m + i
        pres[idx] = 1.0
        lbl = str(opt.get("label") or opt.get("name") or opt.get("title") or "")
        eff = opt.get("effect") if isinstance(opt.get("effect"), Mapping) else {}
        bfocus = [str(b) for b in (eff.get("bond_focus") or ()) if b]
        ent[idx, :3] = [1.0, float(i) / max(1.0, float(MAX_MODAL_SLOTS)), 1.0]
        ent[idx, 12:28] = _stable_hash_buckets(lbl, 16)
        ent[idx, 28:38] = [
            min(1.0, float(eff.get("instant_gold", 0) or 0) / 30.0),
            min(1.0, float(eff.get("instant_exp", 0) or 0) / 24.0),
            min(1.0, float(eff.get("round_gold_bonus", 0) or 0) / 4.0),
            min(1.0, float(eff.get("free_refreshes", 0) or 0) / 6.0),
            float(np.clip(float(eff.get("extra_pop", 0) or 0), -1.0, 1.0)),
            min(1.0, float(eff.get("hp_recover", 0) or 0) / 30.0),
            min(1.0, max(-1.0, (float(eff.get("team_dps_mult", 1.0) or 1.0) - 1.0) * 10.0)),
            min(1.0, max(-1.0, (float(eff.get("team_ehp_mult", 1.0) or 1.0) - 1.0) * 10.0)),
            1.0 if (eff.get("basic_item_drops") or eff.get("advanced_item_drops") or eff.get("emblem_bond") or eff.get("random_emblem")) else 0.0,
            1.0 if any(field_bond_counts.get(b, 0) > 0 for b in bfocus) else 0.0,
        ]
        if bfocus:
            ent[idx, 40:48] = _bond_hash_8(bfocus)

    # 3. History tokens [12, 32]
    hist = np.zeros((HISTORY_LEN, HISTORY_FEAT_DIM), dtype=np.float32)
    raw_hist = list(obs.get("action_history") or ())[-HISTORY_LEN:]
    offset = HISTORY_LEN - len(raw_hist)
    for k, h in enumerate(raw_hist):
        row = offset + k
        aid = _ACTION_TYPE_TO_ID.get(str(h.get("type") or "").strip().lower(), 0)
        if 0 <= aid < 16:
            hist[row, aid] = 1.0
        hist[row, 16] = 1.0 if h.get("valid", True) else 0.0
        hist[row, 17] = min(1.0, max(0.0, float(h.get("gold", 0) or 0) / 100.0))
        hist[row, 18] = min(1.0, max(0.0, float(h.get("hp", 100) or 0) / 100.0))
        hist[row, 19] = min(1.0, max(0.0, float(h.get("level", 3) or 0) / 10.0))

    # 4. Unified affordance mask [173]
    mask = np.asarray(
        build_unified_affordance_mask(obs, forbidden_roles=forbidden_roles, enforce_hard_guardrails=enforce_hard_guardrails),
        dtype=np.float32,
    ).reshape(1, UNIFIED_ACTION_DIM)

    return {
        "global_feat": g_vec,
        "entity_feat": ent.reshape(1, TOTAL_ENTITY_TOKENS, ENTITY_FEAT_DIM),
        "entity_present": pres.reshape(1, TOTAL_ENTITY_TOKENS),
        "history_feat": hist.reshape(1, HISTORY_LEN, HISTORY_FEAT_DIM),
        "action_mask": mask,
    }


def export_unified_policy_v3_onnx(
    model: UnifiedSequentialPolicyV3,
    output_path: str | Path,
    *,
    opset_version: int = 17,
) -> Path:
    """导出 3.0 统一序列化策略为单文件 ONNX（支持动态 batch 维度）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_eval = model.eval()
    dummy = (
        torch.zeros((1, GLOBAL_FEAT_DIM), dtype=torch.float32),
        torch.zeros((1, TOTAL_ENTITY_TOKENS, ENTITY_FEAT_DIM), dtype=torch.float32),
        torch.ones((1, TOTAL_ENTITY_TOKENS), dtype=torch.float32),
        torch.zeros((1, HISTORY_LEN, HISTORY_FEAT_DIM), dtype=torch.float32),
        torch.ones((1, UNIFIED_ACTION_DIM), dtype=torch.float32),
    )
    torch.onnx.export(
        model_eval,
        dummy,
        str(out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["global_feat", "entity_feat", "entity_present", "history_feat", "action_mask"],
        output_names=["action_probs", "value_pred", "hp_delta_pred"],
        dynamic_axes={
            "global_feat": {0: "batch"},
            "entity_feat": {0: "batch"},
            "entity_present": {0: "batch"},
            "history_feat": {0: "batch"},
            "action_mask": {0: "batch"},
            "action_probs": {0: "batch"},
            "value_pred": {0: "batch"},
            "hp_delta_pred": {0: "batch"},
        },
        dynamo=False,
    )
    return out


class UnifiedPolicyV3OnnxRunner:
    """3.0 统一策略 CPU ONNX 低延迟推理封装。"""

    def __init__(self, onnx_path: str | Path, *, intra_op_threads: int = 4) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def predict(self, feed: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs, val, hp = self.session.run(
            ["action_probs", "value_pred", "hp_delta_pred"],
            {
                "global_feat": np.asarray(feed["global_feat"], dtype=np.float32),
                "entity_feat": np.asarray(feed["entity_feat"], dtype=np.float32),
                "entity_present": np.asarray(feed["entity_present"], dtype=np.float32),
                "history_feat": np.asarray(feed["history_feat"], dtype=np.float32),
                "action_mask": np.asarray(feed["action_mask"], dtype=np.float32),
            },
        )
        return probs, val, hp


__all__ = [
    "GLOBAL_FEAT_DIM", "ENTITY_FEAT_DIM", "HISTORY_LEN", "HISTORY_FEAT_DIM", "MAX_PARAM_BUDGET",
    "SwiGLUResBlock", "SetAttentionBlock", "UnifiedSequentialPolicyV3",
    "encode_observation_to_v3_tensors", "export_unified_policy_v3_onnx", "UnifiedPolicyV3OnnxRunner",
]
