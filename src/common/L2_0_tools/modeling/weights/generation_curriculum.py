# -*- coding: utf-8 -*-
"""GenerationCurriculum — [P424] 品牌多代接入执行器（L3 语义层：蒸馏+统一训练接管）

设计（P424 第七章 7.4 落地建议）：
  1. 配置化逐代开关：每个 generation 一个 enabled（16GB 显存按需加载）
  2. embedding 用最新代提纯初始化（老代不注入 embedding，避免符号层混乱）→ 由 T5 装配负责，
     本执行器只提供 teacher 软/硬标签（老代逐层蒸馏软标签 + 最新代硬标签主监督）
  3. 符号域对齐 L1 零成本：三代 Qwen 同词表 151936 → T5 活跃子词表（id_map 29125）一张通吃，
     teacher 在子集空间直接出 logits，与全脑学生 logits 维度一致 → KL 直接对齐
  4. 层数/维度差：teacher 用自身原层数/维度构建只读推理器（StandardTransformerBlock 复用），
     折叠/投影为 P415 已有能力，本执行器不重复实现

角色：只读 teacher（不训练、不注册优化器）→ 供统一训练循环取蒸馏辅助损失（P422 用完即散）。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.config.config_router import load_yaml_config

_logger = logging.getLogger("GenerationCurriculum")


class _TeacherRunner(nn.Module):
    """只读 teacher 前向：子集 embedding + 标准块层栈 + final_norm + 子集 lm_head"""

    def __init__(self, embedding: nn.Embedding, layers: nn.ModuleList,
                 lm_head: nn.Linear, head_dim: int,
                 final_norm: Optional[nn.Module] = None):
        super().__init__()
        self.embedding = embedding
        self.layers = layers
        self.lm_head = lm_head
        self.head_dim = head_dim
        self.final_norm = final_norm
        self.eval()

    def forward(self, input_ids: torch.Tensor, freq_cis: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.no_grad():
            x = self.embedding(input_ids)
            for layer in self.layers:
                x = layer(x, freq_cis, mask)
            if self.final_norm is not None:
                x = self.final_norm(x)
            return self.lm_head(x)


class GenerationCurriculum:
    """品牌多代接入执行器（配置化 + 懒加载 + 软/硬标签蒸馏）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            config = load_yaml_config("model_cognitive_generation_curriculum")
        self._cfg = config.get("curriculum", config)
        self._gens: Dict[str, Dict[str, Any]] = {}
        self._teachers: Dict[str, _TeacherRunner] = {}  # 懒加载缓存
        self._freq_cis: Dict[str, torch.Tensor] = {}
        self._id_map: Optional[torch.Tensor] = None
        self._model_tree = self._load_model_tree()
        self.register_generations()

    # ── 加载 ──────────────────────────────────────────────
    @staticmethod
    def _load_model_tree() -> Dict[str, Any]:
        try:
            tree = load_yaml_config("language_model_tree")
            models = {}
            for m in tree.get("models", []):
                models[m.get("name")] = m
            return models
        except Exception as e:  # noqa: BLE001
            _logger.warning("模型树加载失败: %s", e)
            return {}

    def _load_id_map(self) -> torch.Tensor:
        """T5 活跃子词表映射：id_map.json = {K, UNK_id, id_map:{原id:子集id}}
        返回按子集 id 升序的原 id 数组（(K,)）——teacher 权重行切片用，子集 id 直接索引"""
        if self._id_map is not None:
            return self._id_map
        path = self._cfg.get("id_map_path", "data/datasets/text/vocab/vocab_compact_32k/id_map.json")
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mapping = d.get("id_map", d) if isinstance(d, dict) else d
        if isinstance(mapping, dict):
            pairs = sorted(((int(k), int(v)) for k, v in mapping.items()),
                           key=lambda kv: kv[1])
            orig_ids = [k for k, _ in pairs]
        else:
            orig_ids = list(mapping)
        self._id_map = torch.tensor(orig_ids, dtype=torch.long)
        _logger.info("[P424] 符号域对齐: 活跃子词表 %d（含 UNK）", len(orig_ids))
        return self._id_map

    # ── 登记 ──────────────────────────────────────────────
    def register_generations(self) -> int:
        """从配置 + 模型树登记代际（model_ref 关联 weights_path/维度/层数）"""
        count = 0
        for g in self._cfg.get("generations", []):
            gid = g.get("id")
            ref = g.get("model_ref")
            entry = dict(g)
            if ref and ref in self._model_tree:
                mt = self._model_tree[ref]
                entry.setdefault("weights_path", mt.get("weights_path"))
                entry.setdefault("hidden_dim", mt.get("hidden_dim"))
                entry.setdefault("num_layers", mt.get("num_layers"))
                entry.setdefault("vocab_size", mt.get("vocab_size"))
            if entry.get("weights_path") is None:
                _logger.warning("[P424] 代 %s 缺 weights_path，跳过登记", gid)
                continue
            self._gens[gid] = entry
            count += 1
        _logger.info("[P424] 代际登记 %d 个（enabled=%s）",
                     count, [g for g in self._gens.values() if g.get("enabled")])
        return count

    def get_generations(self, enabled_only: bool = True) -> List[Dict[str, Any]]:
        gens = list(self._gens.values())
        if enabled_only:
            gens = [g for g in gens if g.get("enabled", False)]
        return sorted(gens, key=lambda g: str(g.get("generation", "")))

    # ── teacher 构建 ──────────────────────────────────────
    def load_teacher(self, gen_id: str) -> _TeacherRunner:
        """懒加载 teacher：GGUF → state_dict → 子集提纯 → 标准块只读推理器"""
        if gen_id in self._teachers:
            return self._teachers[gen_id]
        g = self._gens.get(gen_id)
        if g is None:
            raise KeyError(f"未登记代际: {gen_id}")
        t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

        from common.L2_0_tools.seeds.pretrained_inject_gguf import gguf_to_state_dict
        state_dict, cfg, vocab, quant, fp = gguf_to_state_dict(
            g["weights_path"], max_tensors=0)
        if not state_dict:
            raise RuntimeError(f"[P424] {gen_id} GGUF 提取失败: {g['weights_path']}")

        id_map = self._load_id_map()
        emb_full = state_dict["layers.embedding.weight"]
        d_model = int(emb_full.shape[1] or 896)
        n_layers = 0
        for k in state_dict:
            if k.startswith("layers.core_encoder.") and k.endswith(".norm1.weight"):
                n_layers = max(n_layers, int(k.split(".")[2]) + 1)

        # head 结构反推：① QK-norm（Qwen3/3.5：q_norm 维度 = head_dim）
        # ② GGUF cfg head_count（Qwen2.5：896/14=64）③ gcd 兜底
        import math
        a0 = "layers.core_encoder.0.fha._inner."
        has_qk = (a0 + "q_norm.weight") in state_dict
        wq = state_dict[a0 + "W_Q.weight"]
        wk = state_dict[a0 + "W_K.weight"]
        if has_qk:
            head_dim = int(state_dict[a0 + "q_norm.weight"].shape[0])
            n_heads = int(wq.shape[0]) // head_dim
            kv_heads = int(wk.shape[0]) // head_dim
        else:
            n_heads_cfg = int(cfg.get("qwen2.attention.head_count")
                             or cfg.get("num_attention_heads") or 0)
            if n_heads_cfg:
                n_heads = n_heads_cfg
                head_dim = int(wq.shape[0]) // n_heads
                kv_heads = int(wk.shape[0]) // head_dim
            else:
                head_dim = math.gcd(int(wq.shape[0]), int(wk.shape[0]))
                n_heads = int(wq.shape[0]) // head_dim
                kv_heads = int(wk.shape[0]) // head_dim

        # 子集提纯：embedding / lm_head 只取活跃行（teacher 符号空间 → T5 子集）
        if emb_full.shape[0] == id_map.shape[0]:
            emb_sub = emb_full
        else:
            emb_sub = emb_full[id_map]                       # (29125, d)
        # Qwen tied embedding：无独立 lm_head → 回退用 embedding 子矩阵
        if "layers.lm_head.weight" in state_dict:
            lm_full = state_dict["layers.lm_head.weight"]
        else:
            lm_full = emb_full
        if lm_full.shape[0] == id_map.shape[0]:
            lm_sub = lm_full
        else:
            lm_sub = lm_full[id_map]                         # (29125, d)

        # 标准块层栈（复用 four_head_standard_block，参数名与 universal mapping 一致）
        from common.L4_0_engines.language.four_head_standard_block import (
            RMSNorm, StandardTransformerBlock)
        layers = nn.ModuleList()
        d_ff = None
        for i in range(n_layers):
            p = f"layers.core_encoder.{i}."
            a = p + "fha._inner."
            gate = state_dict.get(p + "gate_proj.weight")
            if gate is None:
                gate = state_dict.get(a + "gate_proj.weight")
            up = state_dict.get(p + "ff1.weight")
            if up is None:
                up = gate
            if d_ff is None and gate is not None:
                d_ff = int(gate.shape[0])
            blk = StandardTransformerBlock(
                d_model, n_heads, kv_heads,
                d_ff or 4 * d_model, dropout=0.0, head_dim=head_dim)
            blk.norm1.weight.data.copy_(state_dict[p + "norm1.weight"].float())
            blk.norm2.weight.data.copy_(state_dict[p + "norm2.weight"].float())
            blk.W_Q.weight.data.copy_(state_dict[a + "W_Q.weight"].float())
            blk.W_K.weight.data.copy_(state_dict[a + "W_K.weight"].float())
            blk.W_V.weight.data.copy_(state_dict[a + "W_V.weight"].float())
            blk.out_proj.weight.data.copy_(state_dict[a + "out_proj.weight"].float())
            if blk.W_Q.bias is not None and (a + "W_Q.bias") in state_dict:
                blk.W_Q.bias.data.copy_(state_dict[a + "W_Q.bias"].float())
            if blk.W_K.bias is not None and (a + "W_K.bias") in state_dict:
                blk.W_K.bias.data.copy_(state_dict[a + "W_K.bias"].float())
            if blk.W_V.bias is not None and (a + "W_V.bias") in state_dict:
                blk.W_V.bias.data.copy_(state_dict[a + "W_V.bias"].float())
            blk.gate_proj.weight.data.copy_(state_dict[p + "gate_proj.weight"].float())
            blk.up_proj.weight.data.copy_(state_dict[p + "ff1.weight"].float())
            blk.down_proj.weight.data.copy_(state_dict[p + "ff2.weight"].float())
            # [P424] QK-norm（Qwen3/3.5：q_norm/k_norm 逐 head 归一，缺失层跳过）
            if (a + "q_norm.weight") in state_dict and (a + "k_norm.weight") in state_dict:
                blk.enable_qk_norm(state_dict[a + "q_norm.weight"],
                                   state_dict[a + "k_norm.weight"])
            layers.append(blk)

        emb = nn.Embedding(emb_sub.shape[0], d_model)
        with torch.no_grad():
            emb.weight.copy_(emb_sub.float())
        lm = nn.Linear(d_model, lm_sub.shape[0], bias=False)
        with torch.no_grad():
            lm.weight.copy_(lm_sub.float())

        # 最终 norm（Qwen output_norm）
        final_norm = None
        if "layers.output_norm.weight" in state_dict:
            final_norm = RMSNorm(d_model, eps=1e-6)
            final_norm.weight.data.copy_(state_dict["layers.output_norm.weight"].float())

        runner = _TeacherRunner(emb, layers, lm, head_dim, final_norm)
        self._teachers[gen_id] = runner
        n_params = sum(p.numel() for p in runner.parameters()) / 1e6
        _logger.info("[P424] teacher %s 就绪: %d层 d=%d heads=%d/%d head_dim=%d 子集=%d 参数量 %.1fM",
                     gen_id, n_layers, d_model, n_heads, kv_heads, head_dim,
                     emb_sub.shape[0], n_params)
        return runner

    # ── 软标签 ────────────────────────────────────────────
    def _build_freq_cis(self, gen_id: str, max_seq_len: int) -> torch.Tensor:
        """RoPE 频现表（teacher head_dim 构建，与全脑 _build_freq_cis 同款几何）"""
        if gen_id in self._freq_cis:
            return self._freq_cis[gen_id]
        runner = self._teachers[gen_id]
        head_dim = runner.head_dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cis = torch.stack([torch.cos(freqs), torch.sin(freqs)], dim=-1)  # (max, head_dim//2, 2)
        self._freq_cis[gen_id] = cis
        return cis

    def teacher_logits(self, gen_id: str, input_ids: torch.Tensor,
                       temperature: float = 1.0) -> torch.Tensor:
        """teacher 前向出子集空间 logits（与全脑学生同符号域 → 软标签直接对齐）

        input_ids: 子集索引（0..活跃数），与全脑 forward 输入一致
        """
        runner = self.load_teacher(gen_id)
        # 设备迁移：runner 懒加载于 CPU，输入在 GPU/XPU 时按需搬移（已同设备则零拷贝）
        dev = input_ids.device
        if dev.type != "cpu" and next(runner.parameters()).device != dev:
            runner = runner.to(dev)
        seq_len = input_ids.shape[-1]
        freq_cis = self._build_freq_cis(gen_id, max(seq_len, 512)).to(input_ids.device)
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"),
                                     device=input_ids.device, dtype=torch.float32),
                          diagonal=1)
        logits = runner(input_ids, freq_cis, mask)
        if temperature != 1.0:
            logits = logits / temperature
        return logits

    # ── 蒸馏损失（软+硬标签，挂统一训练循环）─────────────
    def distill_loss(self, student_logits: torch.Tensor, gen_id: str,
                     input_ids: torch.Tensor, labels: torch.Tensor,
                     temperature: Optional[float] = None,
                     alpha: Optional[float] = None,
                     cached_teacher_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        """蒸馏辅助损失：alpha*KL(学生||教师, T) + (1-alpha)*CE(学生, 硬标签)

        student_logits: (b, seq, V_sub) 全脑学生输出（未除温度）
        input_ids:      子集输入（teacher 前向用；传 cached_teacher_logits 时可省略计算）
        labels:         子集硬标签（-100 已屏蔽 → teacher KL 忽略对应位）
        cached_teacher_logits: teacher 冻结 → 固定语料可预缓存软标签，长程训练省去每步前向
        """
        if temperature is None:
            temperature = float(self._cfg.get("temperature", 2.0))
        if alpha is None:
            alpha = float(self._cfg.get("alpha", 0.3))

        with torch.no_grad():
            if cached_teacher_logits is not None:
                t_logits = cached_teacher_logits.to(student_logits.device)
            else:
                t_logits = self.teacher_logits(gen_id, input_ids, temperature=temperature)
        s_logits = student_logits / temperature

        # KL（忽略 padding：labels == -100 位置置零）
        s_log_p = F.log_softmax(s_logits, dim=-1)
        t_p = F.softmax(t_logits, dim=-1)
        kl = F.kl_div(s_log_p, t_p, reduction="none").sum(-1)   # (b, seq)
        valid = labels >= 0
        kl = (kl * valid).sum() / valid.sum().clamp(min=1)

        # CE 硬标签（alpha=1.0 时纯 KL：CE 已由学生主 loss 承担，跳过避免重复）
        if alpha >= 1.0:
            ce = torch.zeros((), device=student_logits.device)
        else:
            ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]),
                                 labels.reshape(-1), ignore_index=-100)

        loss = alpha * kl * (temperature ** 2) + (1 - alpha) * ce
        return loss

    # ── 状态 ──────────────────────────────────────────────
    def get_status(self) -> Dict[str, Any]:
        gens = []
        for gid, g in self._gens.items():
            gens.append({
                "id": gid, "generation": g.get("generation"),
                "enabled": g.get("enabled", False),
                "supervision": g.get("supervision"),
                "weight": g.get("weight"),
                "loaded": gid in self._teachers,
                "weights_path": g.get("weights_path"),
            })
        return {
            "enabled": self._cfg.get("enabled", False),
            "temperature": self._cfg.get("temperature"),
            "hard_label_generation": self._cfg.get("hard_label_generation"),
            "alpha": self._cfg.get("alpha"),
            "generations": gens,
        }
