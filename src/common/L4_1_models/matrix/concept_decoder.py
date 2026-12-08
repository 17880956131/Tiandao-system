# -*- coding: utf-8 -*-
"""
概念流解码器 — 把认知矩阵状态解码为字级语言输出

基于预训练的 unified_model 权重 (53M 参数, 500字词汇表)
把认知矩阵的意识状态作为条件输入，生成字级的中文输出

整个链路端到端可微，支持反向传播训练认知矩阵核心
"""
import logging
from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

logger = logging.getLogger("ConceptDecoder")


class ConceptStreamDecoder(nn.Module):
    """
    概念流解码器
    
    架构:
      认知矩阵状态 → 状态投影 → 条件层归一化 → 解码LSTM → 字级输出
      
    支持:
    - 从 unified_model 加载预训练权重 (embedding + lstm + lm_head)
    - 端到端反向传播
    - 自回归生成
    """

    def __init__(
        self,
        # [Phase 10-补丁5] 消灭硬编码 500：None → 统一读 language_vocab.yaml initial_capacity
        vocab_size: Optional[int] = None,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        state_dim: int = 256,
        num_layers: int = 1,
        pretrained_path: Optional[str] = None,
        embedding_adapter: Optional[Any] = None,
    ):
        super().__init__()
        if vocab_size is None:
            from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
            vocab_size = get_vocab_capacity()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim

        # Embedding 可来自外部 Adapter (Phase 2 SOTA 嫁接), 也可使用内置 nn.Embedding
        self._external_embedding = None
        if embedding_adapter is not None:
            self._external_embedding = embedding_adapter
            self.embed_dim = embedding_adapter.embed_dim
            self.embedding = nn.Identity()  # 占位, 实际前向使用 adapter
            logger.info("使用外部 EmbeddingAdapter (source_dim=%d, target_dim=%d)",
                        embedding_adapter.source_embed_dim, self.embed_dim)
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.lstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.lm_head = nn.Linear(hidden_dim // 2, vocab_size, bias=False)

        self.state_projection = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )

        self.state_gate = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.Sigmoid(),
        )

        if pretrained_path and os.path.exists(pretrained_path):
            self._load_pretrained(pretrained_path)
            logger.info("从 %s 加载预训练权重", pretrained_path)
        elif embedding_adapter is None:
            logger.info("随机初始化解码器 (vocab=%d, embed=%d, hidden=%d)",
                       vocab_size, embed_dim, hidden_dim)
        else:
            logger.info("解码器使用外部 EmbeddingAdapter, 跳过随机初始化")

    def _load_pretrained(self, path: str) -> None:
        """从 unified_model 加载预训练权重（支持 safetensors 和 PyTorch 两种格式）"""
        try:
            # P411: 智能格式自动解析 - 支持 safetensors / PyTorch / GGUF / pickle 等多种格式
            state_dict = self._smart_load_weights(path)

            if 'embedding.weight' in state_dict:
                emb = state_dict['embedding.weight']
                if emb.shape == (self.vocab_size, self.embed_dim):
                    self.embedding.weight.data.copy_(emb)
                    logger.info("  加载 embedding.weight: %s", tuple(emb.shape))
                else:
                    logger.warning("  embedding 形状不匹配: 期望 %s, 实际 %s",
                                   (self.vocab_size, self.embed_dim), tuple(emb.shape))

            if 'lm_head.weight' in state_dict:
                lmh = state_dict['lm_head.weight']
                target_dim = self.hidden_dim // 2
                target_shape = (self.vocab_size, target_dim)
                
                # 自适应形状兼容
                if lmh.shape == target_shape:
                    # 完美匹配，直接加载
                    self.lm_head.weight.data.copy_(lmh)
                    logger.info("  加载 lm_head.weight: %s", tuple(lmh.shape))
                elif lmh.shape[0] == self.vocab_size and lmh.shape[1] >= target_dim:
                    # 列数够，自动截断
                    proj = lmh[:, :target_dim]
                    self.lm_head.weight.data.copy_(proj)
                    logger.info("  加载 lm_head.weight (自适应截断): %s → %s",
                               tuple(lmh.shape), tuple(proj.shape))
                elif lmh.shape[0] == self.vocab_size and lmh.shape[1] < target_dim:
                    # 列数不够，自动填充零
                    pad = torch.zeros(self.vocab_size, target_dim - lmh.shape[1])
                    proj = torch.cat([lmh, pad], dim=1)
                    self.lm_head.weight.data.copy_(proj)
                    logger.info("  加载 lm_head.weight (自适应填充): %s → %s",
                               tuple(lmh.shape), tuple(proj.shape))
                elif lmh.shape[1] == target_dim and lmh.shape[0] >= self.vocab_size:
                    # 行数够，自动截断
                    proj = lmh[:self.vocab_size, :]
                    self.lm_head.weight.data.copy_(proj)
                    logger.info("  加载 lm_head.weight (行截断): %s → %s",
                               tuple(lmh.shape), tuple(proj.shape))
                else:
                    logger.warning("  lm_head 形状不匹配: 期望 %s, 实际 %s (跳过)",
                                   target_shape, tuple(lmh.shape))

            if 'lstm.weight_ih_l0' in state_dict:
                lstm_state = {}
                for key in ['weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0']:
                    full_key = f'lstm.{key}'
                    if full_key in state_dict:
                        t = state_dict[full_key]
                        expected_hidden = self.hidden_dim // 2
                        if t.shape[0] == expected_hidden * 4:
                            lstm_state[key] = t
                            logger.info("  加载 %s: %s", full_key, tuple(t.shape))
                        elif t.shape[0] > expected_hidden * 4:
                            lstm_state[key] = t[:expected_hidden * 4]
                            logger.info("  加载 %s (截断): %s → (%d, %d)",
                                       full_key, tuple(t.shape),
                                       expected_hidden * 4, t.shape[1])
                if lstm_state:
                    self.lstm.load_state_dict(lstm_state, strict=False)

        except Exception as e:
            logger.warning("加载预训练权重失败: %s", e)

    def _smart_load_weights(self, path: str) -> dict:
        """
        智能权重加载器 - 自动检测格式并加载
        
        支持格式:
        1. GGUF (Llama.cpp 量化格式)
        2. safetensors (高性能安全格式)
        3. PyTorch .pt/.pth (原生格式)
        4. pickle .pkl (旧格式)
        5. numpy .npy/.npz (数组格式)
        
        策略:
        - 先读文件头判断格式
        - 再按优先级尝试加载
        - 加载失败自动降级到下一种格式
        """
        import os
        file_size = os.path.getsize(path)
        logger.info("  智能加载权重: %s (%.2f MB)", path, file_size / 1024 / 1024)

        # 按优先级依次尝试
        loaders = [
            # 1. GGUF 格式
            ("GGUF", self._load_gguf_weights),
            # 2. safetensors 格式
            ("safetensors", self._load_safetensors_weights),
            # 3. PyTorch 原生格式
            ("PyTorch", self._load_pytorch_weights),
        ]

        last_error = None
        for fmt_name, loader_fn in loaders:
            try:
                state_dict = loader_fn(path)
                if state_dict and len(state_dict) > 0:
                    logger.info("  ✅ %s 加载成功: %d 个参数", fmt_name, len(state_dict))
                    return state_dict
            except Exception as e:
                last_error = e
                logger.debug("  %s 加载失败: %s", fmt_name, str(e)[:100])
                continue

        # 所有格式都失败
        raise RuntimeError(f"所有格式加载都失败，最后错误: {last_error}")

    def _load_gguf_weights(self, path: str) -> dict:
        """加载 GGUF 格式权重"""
        from common.L4_1_models.transformer.gguf_weight_loader import GGUFWeightLoader
        gguf_loader = GGUFWeightLoader(path)
        gguf_weights = gguf_loader.get_weights()
        
        # 智能键名映射
        state_dict = {}
        key_mapping = {
            'token_embd.weight': 'embedding.weight',
            'output.weight': 'lm_head.weight',
            'lm_head.weight': 'lm_head.weight',
            'embedding.weight': 'embedding.weight',
        }
        for gguf_key, td_key in key_mapping.items():
            if gguf_key in gguf_weights:
                state_dict[td_key] = gguf_weights[gguf_key]
        
        if not state_dict:
            raise ValueError("GGUF 权重中未找到 embedding/lm_head")
        return state_dict

    def _load_safetensors_weights(self, path: str) -> dict:
        """加载 safetensors 格式权重"""
        from safetensors.torch import load_file
        return load_file(path)

    def _load_pytorch_weights(self, path: str) -> dict:
        """加载 PyTorch 原生格式权重"""
        return torch.load(path, map_location='cpu', weights_only=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        state_condition: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播

        Args:
            input_ids: 输入token序列 (B, seq_len)
            state_condition: 认知矩阵状态条件 (B, state_dim)
            hidden: LSTM隐藏状态

        Returns:
            logits: 输出logits (B, seq_len, vocab_size)
            hidden: 新的隐藏状态
        """
        # 走外部 Adapter (Phase 2 SOTA Embedding) 或内置 Embedding
        if self._external_embedding is not None:
            emb = self._external_embedding(input_ids)  # (B, L, adapter.embed_dim)
        else:
            emb = self.embedding(input_ids)  # (B, L, embed_dim)

        state_proj = self.state_projection(state_condition).unsqueeze(1)
        state_g = self.state_gate(state_condition).unsqueeze(1)

        if hidden is None:
            batch_size = input_ids.size(0)
            h0 = state_proj.transpose(0, 1).contiguous()
            c0 = torch.zeros_like(h0)
            hidden = (h0, c0)

        output, new_hidden = self.lstm(emb, hidden)

        output = output * (1.0 + state_g)

        logits = self.lm_head(output)

        return logits, new_hidden

    def generate(
        self,
        state_condition: torch.Tensor,
        max_len: int = 32,
        temperature: float = 0.8,
        top_k: int = 30,
        start_token_id: int = 5,
        end_token_id: int = 6,
        repetition_penalty: float = 1.0,   # [补丁41] 与 Transformer 版接口对齐（防复读）
        min_len: int = 0,                  # [P93] 最小生成长度（防低温度早停）
        prefix_ids: Optional[List[int]] = None,  # [P95] GPT 前缀（prompt tokens）
    ) -> Tuple[List[int], torch.Tensor]:
        """
        自回归生成

        P1-2: 优先走 OpenVINO 推理路径（NPU/GPU），失败回退 PyTorch CPU。
        每步前向调用 dispatcher.infer() 在 NPU/GPU 上执行。

        Args:
            state_condition: 认知矩阵状态 (1, state_dim)
            max_len: 最大生成长度
            temperature: 采样温度
            top_k: top-k 采样
            start_token_id: 起始token (<SOS>=5)
            end_token_id: 结束token (<EOS>=6)

        Returns:
            token_ids: 生成的token列表
            logits: 最后一步的logits (用于计算损失)
        """
        self.eval()
        device = state_condition.device
        # [P95] GPT 前缀：prompt tokens 先逐位前向（LSTM 状态编码前缀），再开始自回归。
        # 过滤 PAD/SOS/EOS 标记（只留真实 token），前缀占位不计入 max_len。
        prefix: List[int] = []
        if prefix_ids:
            prefix = [int(i) for i in prefix_ids if int(i) not in (0, 5, 6)]
            prefix = prefix[:max(1, max_len - 1)]
        generated = [start_token_id] + prefix
        current_id = torch.tensor([[start_token_id]], device=device)
        hidden = None
        last_logits = None

        # P1-2: 检查 OpenVINO 推理后端是否可用
        ov_dispatcher = getattr(self, '_ov_dispatcher', None)
        ov_wrapper = getattr(self, '_ov_wrapper', None)
        use_openvino = (
            ov_dispatcher is not None and
            ov_wrapper is not None and
            'concept_decoder_step' in getattr(ov_dispatcher, '_backends', {}) and
            getattr(ov_dispatcher._backends['concept_decoder_step'], 'device', 'cpu') != 'cpu_fallback'
        )

        # [P1038-S29] 前缀状态缓存（方案乙）：命中跳过前缀前向；未命中/异常回退全量
        _pc = None
        _pc_key = None
        _pc_hit = None
        if prefix and not use_openvino:
            try:
                from common.L2_0_tools.concept_prefix_state_cache import (
                    ensure_prefix_cache, build_prefix_cache_key)
                _pc = ensure_prefix_cache(self)
                if _pc is not None:
                    _pc_key = build_prefix_cache_key(
                        self, prefix, state_condition, None)
                    _pc_hit = _pc.lookup(_pc_key)
            except Exception as e:  # noqa: BLE001 — 缓存异常回退全量
                logger.debug("generate 执行失败: %s", e)
                _pc = None
                _pc_hit = None
                _pc_key = None
        if _pc_hit is not None:
            hidden = _pc_hit["state"]
            current_id = torch.tensor([[int(prefix[-1])]], device=device)
        else:
            # [P95] 前缀前向：逐 token 喂入更新 LSTM hidden（OpenVINO 路径同步）
            for _pid in prefix:
                current_id = torch.tensor([[int(_pid)]], device=device)
                if use_openvino:
                    step_result = self._forward_step_openvino(
                        current_id, state_condition, hidden, ov_wrapper, ov_dispatcher)
                    if step_result is not None:
                        logits_np, hidden = step_result
                        import torch as _t
                        last_logits = _t.from_numpy(logits_np).to(device)
                    else:
                        use_openvino = False
                        logits, hidden = self.forward(current_id, state_condition, hidden)
                        last_logits = logits[:, -1, :]
                else:
                    logits, hidden = self.forward(current_id, state_condition, hidden)
                    last_logits = logits[:, -1, :]
            if _pc is not None and prefix and _pc_key is not None:
                try:
                    _h, _c = hidden
                    _pc.store(_pc_key, (_h.detach(), _c.detach()),
                              saved=len(prefix))
                except Exception as e:  # noqa: BLE001 — 存缓存失败不阻断
                    logger.warning("generate 执行失败: %s", e)
        gen_start = len(generated)  # 此后的新增均视为生成 token

        for _ in range(max_len):
            if use_openvino:
                # OpenVINO 路径：单步前向走 NPU/GPU
                step_result = self._forward_step_openvino(
                    current_id, state_condition, hidden, ov_wrapper, ov_dispatcher)
                if step_result is not None:
                    logits_np, hidden = step_result
                    # logits_np: (1, vocab_size) numpy → tensor
                    import torch as _t
                    last_logits = _t.from_numpy(logits_np).to(device)
                else:
                    # OpenVINO 推理失败，回退到 PyTorch
                    use_openvino = False
                    logits, hidden = self.forward(current_id, state_condition, hidden)
                    last_logits = logits[:, -1, :]
            else:
                # PyTorch 路径（CPU）
                logits, hidden = self.forward(current_id, state_condition, hidden)
                last_logits = logits[:, -1, :]

            logits_step = last_logits / temperature
            # [P92 2026-08-11] 推理屏蔽 PAD/SOS：训练 CE 用 ignore_index=0 忽略 PAD
            # 位置，但生成时 PAD(0) logits 最高（诊断实证 logit 9.889 >> 真实词 ~7.3，
            # P91 标点/单字级输出根因）→ 采样大量 PAD → 解码过滤(0,5,6)后只剩
            # 零星标点/单字。修复：生成池只允许真实词 + EOS（start_token 已作起点）。
            for _ban in (0, 5):
                if 0 <= _ban < logits_step.size(-1):
                    logits_step[0, _ban] = float('-inf')
            # [补丁41] repetition penalty：仅惩罚新生成部分（前缀是 prompt 输入，不应复读惩罚）
            if repetition_penalty > 1.0 and len(generated) > gen_start:
                for gid in set(generated[gen_start:]):
                    gid = int(gid)
                    if 0 <= gid < logits_step.size(-1):
                        if logits_step[0, gid] > 0:
                            logits_step[0, gid] /= repetition_penalty
                        else:
                            logits_step[0, gid] *= repetition_penalty
            if top_k > 0:
                top_k_val = min(top_k, logits_step.size(-1))
                values, indices = torch.topk(logits_step, top_k_val, dim=-1)
                min_val = values[:, -1].unsqueeze(-1)
                logits_step = torch.where(
                    logits_step < min_val,
                    torch.full_like(logits_step, float('-inf')),
                    logits_step
                )
            # [P93] 最小生成长度：未达 min_len 时屏蔽 EOS（防低温度早停）；只算生成部分
            if min_len > 0 and (len(generated) - gen_start) < min_len:
                if 0 <= end_token_id < logits_step.size(-1):
                    logits_step[0, end_token_id] = float('-inf')

            probs = F.softmax(logits_step, dim=-1)
            next_id = torch.multinomial(probs.squeeze(0), 1).item()

            generated.append(next_id)
            current_id = torch.tensor([[next_id]], device=device)

            if next_id == end_token_id:
                break

        return generated, last_logits

    def _forward_step_openvino(self, current_id, state_condition, hidden,
                                wrapper, dispatcher) -> Optional[tuple]:
        """P1-2: 通过 OpenVINO 推理后端执行单步前向（NPU/GPU）

        Args:
            current_id: (1, 1) tensor — 当前 token ID
            state_condition: (1, state_dim) tensor
            hidden: (h, c) 或 None；h/c 可以是 tensor 或 numpy
            wrapper: ConceptDecoderStepWrapper 实例
            dispatcher: InferenceDispatcher 实例

        Returns:
            (logits_np, new_hidden) 或 None（推理失败时）
            logits_np: (1, vocab_size) numpy
            new_hidden: (new_h, new_c) tuple of (1, 1, hidden_out) numpy
        """
        try:
            import numpy as np
            # 初始化 hidden state（与 forward() 中的逻辑对齐）
            if hidden is None:
                # state_projection: (1, state_dim) → (1, hidden_dim//2)
                state_proj = self.state_projection(state_condition).unsqueeze(1)  # (1, 1, hidden_out)
                h0 = state_proj.transpose(0, 1).contiguous()  # (1, 1, hidden_out)
                c0 = torch.zeros_like(h0)
            else:
                # hidden 可能是 numpy（来自上一步 unpack_output）或 tensor
                h0, c0 = hidden
                if not hasattr(h0, 'detach'):
                    h0 = torch.from_numpy(np.asarray(h0, dtype=np.float32))
                    c0 = torch.from_numpy(np.asarray(c0, dtype=np.float32))

            # 打包输入为单张量
            packed = wrapper.pack_input(
                token_id=int(current_id.item()),
                state_condition=state_condition,
                h0=h0,
                c0=c0,
            )
            # 转为 numpy
            packed_np = packed.detach().cpu().numpy()

            # 调用 OpenVINO 推理（NPU/GPU）
            result = dispatcher.infer('concept_decoder_step', packed_np)
            if result is None:
                return None

            # 拆包输出
            logits_np, new_h, new_c = wrapper.unpack_output(result)
            new_hidden = (new_h, new_c)
            return logits_np, new_hidden
        except Exception as e:
            logger.debug("OpenVINO 单步推理失败，回退 PyTorch: %s", e)
            return None


class ConceptDecoderStepWrapper(nn.Module):
    """把 ConceptStreamDecoder 的多输入前向封装为单输入，便于 OpenVINO 编译。

    OpenVINO 后端假设模型是单输入单输出。本 wrapper 将：
      (input_ids, state_condition, h0, c0) → 打包为 (1, packed_dim)
      (logits, new_h, new_c)               → 打包为 (1, packed_out_dim)

    用于 P1-2: 让 concept_decoder 的推理走 NPU/GPU。
    """

    def __init__(self, decoder: 'ConceptStreamDecoder'):
        super().__init__()
        self.decoder = decoder
        self.vocab_size = decoder.vocab_size          # 500
        self.state_dim = decoder.state_dim             # 512 (state_dim*2 from core.py)
        self.hidden_out = decoder.hidden_dim // 2      # 128 (LSTM hidden_size)

        # 打包维度: 1(token) + state_dim + hidden_out*2(h0+c0)
        self.packed_in_dim = 1 + self.state_dim + self.hidden_out * 2
        # 输出维度: vocab_size + hidden_out*2(new_h+new_c)
        self.packed_out_dim = self.vocab_size + self.hidden_out * 2

    def forward(self, packed_input: torch.Tensor) -> torch.Tensor:
        """单输入前向，内部拆包调用 decoder.forward()

        Args:
            packed_input: (1, packed_in_dim) float32
                [0:1]              = token_id (float, 内部转 long)
                [1:1+state_dim]    = state_condition
                [1+state_dim:...]  = h0_flat, c0_flat
        """
        # 拆包
        input_id_float = packed_input[:, 0:1]                       # (1, 1)
        state_cond = packed_input[:, 1:1 + self.state_dim]          # (1, state_dim)
        h0_flat = packed_input[:, 1 + self.state_dim:1 + self.state_dim + self.hidden_out]      # (1, hidden_out)
        c0_flat = packed_input[:, 1 + self.state_dim + self.hidden_out:]                          # (1, hidden_out)

        # float → long for embedding lookup
        input_ids = input_id_float.round().long()                   # (1, 1)

        # reshape hidden state: (1, hidden_out) → (1, 1, hidden_out)
        h0 = h0_flat.unsqueeze(0)  # (1, 1, hidden_out)
        c0 = c0_flat.unsqueeze(0)  # (1, 1, hidden_out)

        # 调用原始 decoder 前向
        logits, (new_h, new_c) = self.decoder(input_ids, state_cond, (h0, c0))

        # 取最后一步 logits: (1, 1, vocab_size) → (1, vocab_size)
        logits_last = logits[:, -1, :]

        # 打包输出: (1, vocab_size + hidden_out*2)
        new_h_flat = new_h.squeeze(0)  # (1, hidden_out)
        new_c_flat = new_c.squeeze(0)  # (1, hidden_out)
        return torch.cat([logits_last, new_h_flat, new_c_flat], dim=1)

    def pack_input(self, token_id: int, state_condition, h0, c0) -> torch.Tensor:
        """将 Python 侧的输入打包为单张量

        Args:
            token_id: int token ID
            state_condition: (1, state_dim) 或 (state_dim,) tensor
            h0, c0: (1, 1, hidden_out) 或 (hidden_out,) tensor
        Returns:
            (1, packed_in_dim) float32 tensor
        """
        tid = torch.tensor([[float(token_id)]], dtype=torch.float32)

        # state_condition 对齐到 self.state_dim
        sc_flat = state_condition.float().view(1, -1)
        if sc_flat.size(1) >= self.state_dim:
            sc = sc_flat[:, :self.state_dim]
        else:
            pad = torch.zeros(1, self.state_dim - sc_flat.size(1))
            sc = torch.cat([sc_flat, pad], dim=1)

        # h0, c0 展平对齐到 self.hidden_out
        h0f = h0.float().view(1, -1)[:, :self.hidden_out]
        if h0f.size(1) < self.hidden_out:
            pad = torch.zeros(1, self.hidden_out - h0f.size(1))
            h0f = torch.cat([h0f, pad], dim=1)
        c0f = c0.float().view(1, -1)[:, :self.hidden_out]
        if c0f.size(1) < self.hidden_out:
            pad = torch.zeros(1, self.hidden_out - c0f.size(1))
            c0f = torch.cat([c0f, pad], dim=1)

        return torch.cat([tid, sc, h0f, c0f], dim=1)

    def unpack_output(self, packed_output) -> tuple:
        """将 wrapper 输出拆包为 (logits, new_h, new_c)

        Args:
            packed_output: numpy (1, packed_out_dim) 或 tensor
        Returns:
            logits: (1, vocab_size) numpy
            new_h: (1, 1, hidden_out) numpy
            new_c: (1, 1, hidden_out) numpy
        """
        import numpy as np
        if hasattr(packed_output, 'detach'):
            po = packed_output.detach().cpu().numpy()
        else:
            po = np.asarray(packed_output, dtype=np.float32)
        po = po.reshape(-1)
        logits = po[:self.vocab_size].reshape(1, self.vocab_size)
        new_h = po[self.vocab_size:self.vocab_size + self.hidden_out].reshape(1, 1, self.hidden_out)
        new_c = po[self.vocab_size + self.hidden_out:].reshape(1, 1, self.hidden_out)
        return logits, new_h, new_c





