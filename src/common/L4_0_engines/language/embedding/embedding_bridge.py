# -*- coding: utf-8 -*-
"""EmbeddingBridge — 第三方 EmbeddingGemma-300m 权重桥接（bridge 模式）

[P415] 第三方模型统一接入：embedding 区域 bridge 模式
[P422] 外部权重=老师，参数扩散进全脑（用完即散，最终全脑自建嵌入）

作用：
    1. embed_token_ids(token_ids) → [N, 768] 句向量（GGUF 权重直算，离线可用）
    2. embed(text)               → [768]（依赖 tokenizer；缺文件时降级）
    3. to_brain(features)        → 768 → 全脑语义认知矩阵（参数扩散入口）

结构：
    embeddinggemma-300m Q4_0 GGUF（本地 265MB）
    ├─ gguf 库反量化 → encoder 权重 state_dict
    ├─ 前向：embedding + 层 + norm → 句向量（pooled）
    └─ tokenizer 缺失 → embed(text) 降级（只支持 token_ids 前向，待下载 tokenizer）

注册：
    configs/model/language_model_tree.yaml  models.embeddinggemma-300m（bridge_class 指向本类）

日期: 2026-09-29
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("EmbeddingBridge")

# 全脑语义认知矩阵维度（language/knowledge）
BRAIN_LANGUAGE_DIM = 128
# EmbeddingGemma-300m 隐藏维度
GEMMA_HIDDEN = 768


class EmbeddingBridge:
    """bridge 模式：EmbeddingGemma GGUF 外部权重 → 全脑语义认知矩阵"""

    def __init__(
        self,
        encoder_path: str = "data/models/embedding/embeddinggemma-300m-Q4_0.gguf",
        hidden_dim: int = BRAIN_LANGUAGE_DIM,
        tokenizer_dir: Optional[str] = None,
        keep_quantized: bool = False,
    ):
        """keep_quantized=True：[P556 阶段3] 量化态常驻——加载保持 GGUF 原始
        量化字节（存储=内存=int8 常驻，~1/8 内存），前向按层分块反量化进
        GEMM（= 正常低精度推理，非"一次性全量 dequantize 回 fp32"）。
        默认 False 保持 float 全量加载（兼容存量路径）。"""
        self.encoder_path = encoder_path
        self.target_dim = hidden_dim
        self.tokenizer_dir = tokenizer_dir
        self.keep_quantized = keep_quantized
        self.available = False
        self.tokenizer_ready = False
        self._weights: Dict[str, Any] = {}
        self._config = {}
        self.projection = None

        try:
            path = str(encoder_path)
            if not Path(path).exists():
                logger.warning("Embedding GGUF 不存在: %s", path)
                return
            self._weights, self._config = self._load_gguf_weights(path, keep_quantized)
            if not self._weights:
                logger.warning("Embedding GGUF 权重读取为空")
                return
            import torch
            # 768 → 128 投影（参数扩散层：初始随机，后续可被全脑训练接管）
            self.projection = torch.nn.Linear(GEMMA_HIDDEN, self.target_dim)
            self.projection.eval()
            self.available = True
            logger.info(
                "EmbeddingBridge 就绪: %s (%d 张量, 层数=%s, 量化态常驻=%s)",
                path, len(self._weights), self._config.get("n_layers", "?"),
                keep_quantized,
            )
            # tokenizer 检测：可从显式目录或同目录 .model 文件加载
            self._setup_tokenizer()
        except Exception as e:
            logger.warning("EmbeddingBridge 加载失败: %s", e)

    # ── GGUF 权重读取（keep_quantized=True：保持原始量化字节，不一次性反量化）──
    @staticmethod
    def _load_gguf_weights(gguf_path: str,
                           keep_quantized: bool = False) -> (Dict[str, Any], Dict[str, Any]):
        """读取 GGUF 权重和元信息。

        keep_quantized=False（默认）：全量反量化回 float32（兼容存量路径）；
        keep_quantized=True（[P556 阶段3]）：量化张量保持原始量化字节
        {"quant": 原始 uint8, "type": GGUFQuantType, "shape": 原形状}，
        存储=内存=int8 常驻（~1/8 内存），前向按层分块反量化（低精度推理）。
        """
        try:
            from gguf import GGUFReader, dequantize
        except ImportError as e:
            logger.debug("_load_gguf_weights 执行失败: %s", e)
            raise ImportError("gguf 库未安装，无法读取 GGUF 权重")

        reader = GGUFReader(gguf_path)
        weights: Dict[str, Any] = {}
        config: Dict[str, Any] = {}
        for t in reader.tensors:
            name = t.name
            data = t.data
            if data.dtype in (np.uint8, np.uint16, np.uint32):
                try:
                    if keep_quantized:
                        # [P556 阶段3] 量化态常驻：存原始量化字节（不反量化）
                        weights[name] = {
                            "quant": np.asarray(t.data).copy(),
                            "type": t.tensor_type,
                            "shape": tuple(t.shape),
                        }
                        continue
                    # [P556] 修复：dequantize 需 ndarray（t.data），传 t 对象导致全部量化
                    # 张量（Q4_0/Q8_0，含 token_embd）反量化失败被跳过 → 特征全零
                    data = dequantize(np.asarray(t.data), t.tensor_type)
                except Exception as e:
                    logger.warning("_load_gguf_weights 执行失败: %s", e)
                    logger.warning("无法反量化: %s (dtype=%s)，跳过", name, data.dtype)
                    continue
            if isinstance(data, np.ndarray):
                weights[name] = np.asarray(data, dtype=np.float32)
        # 元信息（层数/维度）
        for k, v in reader.fields.items():
            try:
                arr = v.parts[0] if hasattr(v, "parts") and v.parts else None
                if arr is not None:
                    config[k] = str(arr) if hasattr(arr, "decode") else arr
            except Exception as e:
                logger.warning("_load_gguf_weights 执行失败: %s", e)
        if "embeddinggemma" in str(gguf_path).lower() or "gemma" in str(gguf_path).lower():
            config["model_family"] = "embeddinggemma"
        return weights, config

    def _get_weight(self, name: str) -> np.ndarray:
        """按名取权重：量化态 → 分块反量化回 float（= 正常低精度推理）；
        float 态 → 直接返回。L8：缺失返回零阵。

        [P556 阶段3 修复] gguf dequantize 输出为转置布局 (in, out)，与
        float 全量路径（不 reshape 直存 deq 输出）布局一致——量化态反量化
        不得 reshape 回 GGUF 原始 (out, in)，否则语义颠倒（token_embd 变
        262144 列 → matmul 维度爆炸）。"""
        v = self._weights.get(name)
        if v is None:
            return np.zeros((0, 0), dtype=np.float32)
        if isinstance(v, dict) and "quant" in v:
            try:
                from gguf import dequantize
                deq = dequantize(v["quant"], v["type"])
                # copy：dequantize 输出只读，torch.from_numpy 需 writable
                return np.array(deq, dtype=np.float32, copy=True)  # 保持 deq 布局（in,out），与 float 路径一致
            except Exception as e:  # noqa: BLE001 — L8 降级零阵
                logger.warning("量化态反量化失败 %s: %s（返回零阵）", name, e)
                return np.zeros(v.get("shape", (0, 0)), dtype=np.float32)
        return v

    def _setup_tokenizer(self) -> None:
        """尝试加载 tokenizer（transformers GemmaTokenizer；缺文件则降级）"""
        try:
            from transformers import AutoTokenizer
            cands = []
            if self.tokenizer_dir:
                cands.append(self.tokenizer_dir)
            base = Path(self.encoder_path).parent
            cands += [str(base), str(Path(base, "tokenizer"))]
            for c in cands:
                if c and Path(c).exists() and any(Path(c).glob("*.model")):
                    self._tokenizer = AutoTokenizer.from_pretrained(c, local_files_only=True)
                    self.tokenizer_ready = True
                    logger.info("Embedding tokenizer 就绪: %s", c)
                    return
            logger.warning("Embedding tokenizer 未找到（缺 .model 文件），embed(text) 降级，仅支持 token_ids")
        except Exception as e:
            logger.warning("Embedding tokenizer 加载失败: %s", e)

    # ── 嵌入接口 ────────────────────────────────────────────
    def embed_token_ids(self, token_ids: List[int]) -> np.ndarray:
        """token 序列 → 句向量 [768]（GGUF 权重直算，离线可用）"""
        if not self.available:
            return np.zeros(GEMMA_HIDDEN, dtype=np.float32)
        try:
            import torch
            ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)
            x = self._forward(ids)
            # 均值池化 → 句向量（EmbeddingGemma 使用最后 token / 均值策略）
            vec = x.mean(dim=1).squeeze(0).numpy().astype(np.float32)
            return vec
        except Exception as e:
            logger.warning("Embedding 前向失败: %s", e)
            return np.zeros(GEMMA_HIDDEN, dtype=np.float32)

    def embed(self, text: str) -> np.ndarray:
        """文本 → 句向量 [768]（需 tokenizer；缺文件返回零向量并告警）"""
        if not self.tokenizer_ready:
            logger.warning("embed(text) 不可用：缺 tokenizer（embed_token_ids 可用）")
            return np.zeros(GEMMA_HIDDEN, dtype=np.float32)
        try:
            ids = self._tokenizer(text, return_tensors="pt")["input_ids"][0].tolist()
            return self.embed_token_ids(ids)
        except Exception as e:
            logger.warning("embed(text) 失败: %s", e)
            return np.zeros(GEMMA_HIDDEN, dtype=np.float32)

    def _forward(self, ids: Any) -> Any:
        """最小 gemma encoder 前向（embedding + 层堆叠 + final_norm）

        [P556 阶段3] 权重经 _get_weight 取用：量化态时按层分块反量化进
        GEMM（= 正常低精度推理，非一次性全量 dequantize 回 fp32）。
        """
        import torch
        w = self._weights
        get = self._get_weight
        n_layers = self._config.get("n_layers", None)
        # 从权重推断层数
        if n_layers is None:
            n_layers = 0
            while f"blk.{n_layers}.attn_q.weight" in w:
                n_layers += 1
        tok_emb = torch.from_numpy(get("token_embd.weight"))
        # 若 GGUF 未含 token_embd（仅 query 场景），无法前向 → 降级零向量
        if tok_emb.numel() == 0:
            return torch.zeros(1, ids.shape[1], GEMMA_HIDDEN)
        x = tok_emb[ids]  # [1, T, 768]
        for i in range(n_layers):
            h = x
            # attn：GQA 自注意力（embeddinggemma 架构：q=768, k/v=256 → 3 组共享 kv）
            # 权重约定：W @ h^T 得 (1, dim, T)；head_dim=256
            q = torch.from_numpy(get(f"blk.{i}.attn_q.weight")) @ h.transpose(1, 2)   # (1,768,T)
            k = torch.from_numpy(get(f"blk.{i}.attn_k.weight")) @ h.transpose(1, 2)   # (1,256,T)
            v = torch.from_numpy(get(f"blk.{i}.attn_v.weight")) @ h.transpose(1, 2)   # (1,256,T)
            head_dim = k.shape[1]
            n_groups = max(1, q.shape[1] // head_dim)
            B = h.shape[0]
            q = q.reshape(B, n_groups, head_dim, -1)             # (B,G,H,T)
            k = k.reshape(B, 1, head_dim, -1)                    # (B,1,H,T)
            v = v.reshape(B, 1, head_dim, -1)                    # (B,1,H,T)
            attn = torch.softmax((q.transpose(-2, -1) @ k) / (head_dim ** 0.5), dim=-1)  # (B,G,T,T)
            o = attn @ v.transpose(-2, -1)                       # (B,G,T,H)
            o = o.reshape(B, -1, h.shape[1])                     # (B,768,T)
            o_proj = torch.from_numpy(get(f"blk.{i}.attn_output.weight"))  # (768,768)
            if o_proj.numel() > 0:
                o = o_proj @ o                                   # (B,768,T)
            x = h + o.transpose(1, 2)                            # (B,T,768)
            # RMSNorm 未在层内（Gemma 用 pre-norm 权重），FFN（gate/up/down）
            ff_w = get(f"blk.{i}.ffn_gate.weight")
            if ff_w.size != 0:
                gate = torch.from_numpy(ff_w) @ x.transpose(1, 2)  # (1,1152,T)
                up = torch.from_numpy(get(f"blk.{i}.ffn_up.weight")) @ x.transpose(1, 2)
                down = torch.from_numpy(get(f"blk.{i}.ffn_down.weight"))  # (768,1152)
                if down.numel() > 0:
                    x = x + (down @ (torch.nn.functional.silu(gate) * up)).transpose(1, 2)  # (B,T,768)
        final_norm = torch.from_numpy(get("output_norm.weight"))
        if final_norm.numel() > 0:
            rms = (x ** 2).mean(dim=-1, keepdim=True) + 1e-6
            x = x / torch.sqrt(rms) * final_norm.view(1, 1, -1)
        return x

    def to_brain(self, features: np.ndarray) -> np.ndarray:
        """768 → 128 投影 → 全脑语义认知矩阵特征 [1, 128]"""
        if self.projection is None or len(features) == 0:
            return np.zeros((1, self.target_dim), dtype=np.float32)
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(features, dtype=np.float32))
            if x.dim() == 1:
                x = x.unsqueeze(0)
            proj = self.projection(x)
        return proj.squeeze(0).numpy().astype(np.float32)

    def text_to_brain(self, text: str) -> np.ndarray:
        """端到端：文本 → 句向量 → 投影 → 全脑 128 维（tokenizer 就绪后可用）"""
        return self.to_brain(self.embed(text))

    # ── 状态 ────────────────────────────────────────────────
    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "encoder_path": self.encoder_path,
            "embed_dim": GEMMA_HIDDEN,
            "brain_dim": self.target_dim,
            "tokenizer_ready": self.tokenizer_ready,
            "tensor_count": len(self._weights),
            "config": self._config,
        }


__all__ = ["EmbeddingBridge", "BRAIN_LANGUAGE_DIM", "GEMMA_HIDDEN"]
