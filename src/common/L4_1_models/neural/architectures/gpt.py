# -*- coding: utf-8 -*-
import math
import torch
import inspect
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from common.L3_0_base import IModel
from common.L1_0_definitions.config.gpt_config import GPTConfig
import logging
_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_1_models.cognitive.cognitive_matrix import CognitiveMatrix
except ImportError as e:
    _logger.debug("gpt 执行失败: %s", e)
    CognitiveMatrix = None


class MultiInputSequential(nn.Sequential):
    def forward(self, *inputs):
        # 检查是否有frequency_features参数
        frequency_features = None
        if len(inputs) > 2:
            x, attn_mask, frequency_features = inputs
            for module in self._modules.values():
                x, attn_mask = module(x, attn_mask, frequency_features)
            return x, attn_mask
        else:
            for module in self._modules.values():
                if type(inputs) == tuple:
                    inputs = module(*inputs)
                else:
                    inputs = module(inputs)
            return inputs


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional,
                             'scaled_dot_product_attention')
        if not self.flash:
            print("Flash Attention requires PyTorch >= 2.0. Using normal attention.")
            self.register_buffer("bias", torch.tril(torch.ones(
                config.max_length, config.max_length)).view(1, 1, config.max_length, config.max_length))

    def forward(self, x, attn_mask, frequency_features=None):
        B, T, C = x.shape

        query, key, value = self.c_attn(x).split(self.n_embd, dim=2)
        query = query.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        key = key.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        value = value.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # 融合频率特征到注意力计算
        if frequency_features is not None:
            # 这里可以添加频率特征对注意力的调制
            # 例如,使用频率特征调整查询和键
            pass

        if self.flash:
            out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            attn_mask = torch.tril(torch.ones(B, T, T)).unsqueeze(1)
            qK = query @ key.transpose(-2, -1) * \
                (1.0 / math.sqrt(query.shape[-1]))
            qK = qK + attn_mask
            qK = F.softmax(qK, dim=-1)
            qK = self.attn_dropout(qK)
            out = qK @ value

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.c_proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.out = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.out(x)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa_head = CausalSelfAttention(config)
        self.feed_fwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x, attn_mask, frequency_features=None):
        x = x + self.sa_head(self.ln1(x), attn_mask, frequency_features)
        x = x + self.feed_fwd(self.ln2(x))
        return x, attn_mask


class GPT(nn.Module, IModel):
    def __init__(self, config):
        super().__init__()
        self.embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.positional_embedding = nn.Embedding(
            config.max_length, config.n_embd)
        # 添加频率特征嵌入
        self.frequency_dim = 4  # 频率特征维度
        self.frequency_embedding = nn.Linear(self.frequency_dim, config.n_embd)
        self.blocks = MultiInputSequential(
            *[Block(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.max_length = config.max_length
        self.config = config
        self.apply(self._init_weights)

    def get_name(self):
        return "gpt"

    def get_type(self):
        return "neural"

    def get_config(self):
        return self.config.to_dict() if hasattr(self.config, 'to_dict') else {}

    def update(self, model_data):
        if 'weights' in model_data:
            self.load_state_dict(model_data['weights'])
            return True
        return False

    def save(self, path):
        torch.save({
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict() if hasattr(self.config, 'to_dict') else {}
        }, path)

    def load(self, path):
        checkpoint = torch.load(path)
        self.load_state_dict(checkpoint["model_state_dict"])
        if "config" in checkpoint:
            self.config = GPTConfig.from_dict(checkpoint["config"])

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, attention_mask=None, target=None, pad_token=None, frequency_features=None):
        B, T = idx.shape

        tok_emb = self.embedding_table(idx)
        pos_emb = self.positional_embedding(torch.arange(T, device=idx.device))

        # 融合频率特征
        if frequency_features is not None:
            # 确保频率特征是张量
            if not isinstance(frequency_features, torch.Tensor):
                frequency_features = torch.tensor(
                    frequency_features, device=idx.device, dtype=torch.float32)
            # 调整形状并进行嵌入
            freq_emb = self.frequency_embedding(
                frequency_features).unsqueeze(1).repeat(1, T, 1)
            x = tok_emb + pos_emb + freq_emb
            # 传递频率特征给blocks
            x, _ = self.blocks(x, attention_mask, frequency_features)
        else:
            x = tok_emb + pos_emb
            x, _ = self.blocks(x, attention_mask)
        logits = self.lm_head(x)

        if target is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            target = target.view(-1)
            if pad_token is not None:
                loss = F.cross_entropy(logits, target, ignore_index=pad_token)
            else:
                loss = F.cross_entropy(logits, target)
        return (logits, loss)

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        fused_available = 'fused' in inspect.signature(
            torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args)
        return optimizer

    def generate(self, idx: Tensor, max_tokens_generate: int, temperature=0.8, top_k=0, top_p=0.9, frequency_features=None):
        for _ in range(max_tokens_generate):
            idx_condition = idx[:, -self.max_length:]

            # 动态获取频率特征
            if frequency_features is None:
                try:
                    if CognitiveMatrix is None:
                        raise ImportError("CognitiveMatrix 不可用")
                    cm = CognitiveMatrix()
                    frequency_features = cm.get_dynamic_frequency()
                except Exception as e:
                    print(f"获取频率特征失败: {e}")
                    frequency_features = None

            logits, loss = self.forward(
                idx_condition, frequency_features=frequency_features)
            logits = logits[:, -1, :] / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if top_p > 0:
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True)
                cumulative_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:,
                                         1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                logits[sorted_indices_to_remove] = -float('Inf')
            probs = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    def process_with_context(self, text, context=None):
        """使用上下文处理文本

        Args:
          text: 输入文本
          context: 上下文信息

        Returns:
          处理后的文本输出
        """
        if context:
            # 整合上下文信息
            # 这里需要根据实际的文本处理逻辑进行调整
            # 例如,将上下文作为前缀添加到输入文本中
            context_text = " ".join(
                [f"{k}: {v}" for k, v in context.items() if isinstance(v, str)])
            enhanced_text = f"Context: {context_text}\nInput: {text}"
            # 这里需要将文本转换为模型可接受的张量格式
            # 暂时返回增强后的文本作为示例
            return enhanced_text
        return text
