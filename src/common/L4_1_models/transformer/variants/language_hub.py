# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
language_hub.py
Transformer 语言理解中枢

将 Transformer 升级为语言理解中枢，作为自然语言与认知意识矩阵、世界模型之间的桥梁。

职责：
· 自然语言理解：将用户输入转化为语义向量，供认知意识矩阵吸收
· 认知状态解码：将认知意识矩阵的波动状态翻译为人类可读的语言描述
· 世界模型查询：将语言描述的场景/问题转换为世界模型的初始条件或查询
· 跨模态对齐：在语言、意识状态、物理模拟之间建立统一的表示空间
"""

import os
import zlib
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
from common.L1_0_definitions.brand import get_logger

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR
from common.L1_0_definitions.types.modeling.transformer.language_hub_types import HubMode, HubOutput
# [P1050 修复] 原误写 logging.getLogger 但模块级未 import logging（导入期 NameError）；
# 复用本文件已导入的 brand get_logger，接口等价。
_logger = get_logger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
except ImportError as e:
    _logger.debug("language_hub 执行失败: %s", e)
    WeightRegistry = None

try:
    from common.L2_0_tools.training.train_system.gradient_checkpoint import CheckpointWrapper
except Exception as e:  # noqa: BLE001 — 解包为可选增强，导入失败退化为不解包
    _logger.warning("language_hub 执行失败: %s", e)
    CheckpointWrapper = None


def _unwrap_ckpt_wrappers(module):
    """递归解包子树上的 CheckpointWrapper（契约操作，不 try/except 吞业务错）。

    训练装配期 apply_checkpointing 会把命中 checkpoint_layers 的子模块（含
    ModuleList/ParameterList 这类可下标容器）包成 CheckpointWrapper；该包装器是
    nn.Module 子类、真实模块挂在 .module，但未定义 __getitem__，于是内部
    ``container[i]`` 抛 ``'CheckpointWrapper' object is not subscriptable``。
    修法与 e2e_language_bridge._unwrap_checkpoint_wrappers 同契约：遇包装器即用
    ``.module`` 原地 setattr 重挂同一 nn.Module 对象（Parameter 不复制、权重联动不断），
    再递归进内层。eval/no_grad 下包装器 forward 本就透传，解包无行为差异。
    """
    if not isinstance(module, nn.Module) or CheckpointWrapper is None:
        return
    for name, child in list(module.named_children()):
        if isinstance(child, CheckpointWrapper):
            inner = child.module
            setattr(module, name, inner)
            _unwrap_ckpt_wrappers(inner)
        else:
            _unwrap_ckpt_wrappers(child)


class LanguageUnderstandingHub(nn.Module):
    """
    Transformer 语言理解中枢
    连接认知意识矩阵与世界模型的核心模块
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: Dict[str, Any] = None):
        if getattr(self, '_initialized', False):
            return
        self._initialized = True
        super().__init__()

        self.config = config or {}
        self.hidden_size = self.config.get('hidden_size', 768)
        self.vocab_size = self.config.get('vocab_size', 50000)
        self.consciousness_dim = self.config.get('consciousness_dim', 512)
        self.world_params_dim = self.config.get('world_params_dim', 256)

        # P30-1: 延迟加载 TiandaoTokenizer，用于 token ids ↔ 文本互转
        self._tokenizer_instance = None
        
        # 基础 Transformer 组件
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=self.config.get('num_heads', 12),
            dim_feedforward=self.config.get('ff_dim', 3072),
            dropout=self.config.get('dropout', 0.1),
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, 
                                                  num_layers=self.config.get('num_layers', 12))
        
        # 输出头
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size)
        
        # 投影到认知意识矩阵维度
        self.consciousness_proj = nn.Linear(self.hidden_size, self.consciousness_dim)
        
        # 投影到世界模型参数空间
        self.world_model_proj = nn.Linear(self.hidden_size, self.world_params_dim)
        
        # 反向：从认知矩阵到语言
        self.consciousness_to_lang = nn.Linear(self.consciousness_dim, self.hidden_size)
        
        # 反向：从世界模型到语言
        self.world_to_lang = nn.Linear(self.world_params_dim, self.hidden_size)
        
        # 跨模态融合层
        self.cross_modal_fusion = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        
        print(f"🔌 语言理解中枢初始化完成 (hidden_size={self.hidden_size})")
    
    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                consciousness_state: Optional[torch.Tensor] = None,
                world_state: Optional[torch.Tensor] = None) -> HubOutput:
        """
        输入 token ids，输出语义向量及语言模型分布
        """
        # [契约解包] 每次 forward 都解包（不做一次性守卫）：
        #   训练装配 apply_checkpointing 在推理首调之后才执行（PID 88520 实测：
        #   17:09 首次 enable → 17:14:48 二次 enable 重包装，首调已置
        #   _ckpt_unwrapped=True → 17:14:55 起 hub.forward 内 self.transformer
        #   被重包但守卫跳过解包，子树容器[i] 抛 not subscriptable）。
        #   _unwrap_ckpt_wrappers 本身幂等（无包装器时仅走一遍 named_children，
        #   微秒级），eval/no_grad 下与透传等价，不改训练计算图。
        _unwrap_ckpt_wrappers(self)
        emb = self.embedding(input_ids)
        
        if consciousness_state is not None or world_state is not None:
            emb = self._fuse_with_states(emb, consciousness_state, world_state)
        
        if attention_mask is not None:
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None
        
        encoded = self.transformer(emb, src_key_padding_mask=src_key_padding_mask)
        cls_embed = encoded[:, 0, :]
        logits = self.lm_head(encoded)
        consciousness_input = self.consciousness_proj(cls_embed)
        world_params = self.world_model_proj(cls_embed)
        
        return HubOutput(
            cls_embed=cls_embed,
            logits=logits,
            consciousness_input=consciousness_input,
            world_params=world_params
        )
    
    def _fuse_with_states(self, lang_emb: torch.Tensor, 
                          consciousness_state: Optional[torch.Tensor],
                          world_state: Optional[torch.Tensor]) -> torch.Tensor:
        """
        将语言嵌入与认知状态、世界状态进行跨模态融合
        """
        lang_emb.size(0)
        seq_len = lang_emb.size(1)
        
        cog_embed = None
        world_embed = None
        
        if consciousness_state is not None:
            cog_embed = self.consciousness_to_lang(consciousness_state)
            cog_embed = cog_embed.unsqueeze(1).expand(-1, seq_len, -1)
        
        if world_state is not None:
            world_embed = self.world_to_lang(world_state)
            world_embed = world_embed.unsqueeze(1).expand(-1, seq_len, -1)
        
        if cog_embed is not None and world_embed is not None:
            combined = torch.cat([lang_emb, cog_embed, world_embed], dim=-1)
            fused = self.cross_modal_fusion(combined)
        elif cog_embed is not None:
            fused = (lang_emb + cog_embed) / 2
        elif world_embed is not None:
            fused = (lang_emb + world_embed) / 2
        else:
            fused = lang_emb
        
        return fused
    
    def encode_consciousness(self, consciousness_state: torch.Tensor) -> torch.Tensor:
        """将认知意识矩阵状态编码为语言隐空间向量"""
        return self.consciousness_to_lang(consciousness_state)

    def encode_world_state(self, world_state: torch.Tensor) -> torch.Tensor:
        """将世界模型状态编码为语言隐空间向量"""
        return self.world_to_lang(world_state)

    # ═══════════════════════════════════════════════════════
    # P30-1: Tokenizer 集成 — 打通 token_ids ↔ 文本
    # ═══════════════════════════════════════════════════════
    def _get_tokenizer(self):
        """延迟加载 TiandaoTokenizer 单例（避免循环导入和启动开销）"""
        if self._tokenizer_instance is not None:
            return self._tokenizer_instance
        try:
            from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
            self._tokenizer_instance = get_tokenizer()
            return self._tokenizer_instance
        except Exception as e:
            import logging
            get_logger("language_hub").debug(
                'TiandaoTokenizer 加载失败: %s', e)
            return None

    def encode_text(self, text: str, max_len: int = 256) -> torch.Tensor:
        """将中文文本编码为 token ids 张量（供 forward 使用）

        Args:
            text: 输入文本
            max_len: 最大长度

        Returns:
            token_ids 张量，shape = (1, seq_len)
        """
        tok = self._get_tokenizer()
        if tok is None:
            # fallback：用确定性哈希映射到 vocab 区间
            # 必须用 crc32 而非内置 hash()：str 的 hash 受 PYTHONHASHSEED 加盐，
            # 跨进程不稳定（实测同一字符在 seed=0/1/12345/未设 下分别映射为
            # 643/945/439/958），会让文本向量在不同进程间不可复现，
            # 进而使依赖该路径的记忆/检索一致性失效。
            ids = [(zlib.crc32(ch.encode('utf-8')) % (self.vocab_size - 10) + 10) for ch in text[:max_len]]
            return torch.tensor([ids], dtype=torch.long)
        ids = tok.encode(text, max_len=max_len)
        # 映射到 model vocab 区间。仅当 tokenizer 词表 > model vocab_size 才会发生溢出。
        # 原实现 `i % vocab_size` 是**静默循环折叠**：id=2085 被折回 0，与真实 token 0 撞同一个
        # embedding 行，属隐性语义污染且无法从日志察觉。改为一次性告警 + 截断到末位：
        # 截断同样有损，但把"词表未对齐"暴露出来；正解是把 config 的 vocab_size 与
        # tokenizer 词表对齐（当前 model 50000 > tokenizer 2085，故实际不触发）。
        if ids and max(ids) >= self.vocab_size:
            if not getattr(self, "_vocab_overflow_warned", False):
                get_logger("language_hub").warning(
                    "[language_hub] tokenizer id 溢出 model vocab_size=%d (max id=%d)，"
                    "将截断至 %d；应对齐 vocab_size 配置而非靠折叠掩盖",
                    self.vocab_size, max(ids), self.vocab_size - 1)
                self._vocab_overflow_warned = True
            ids = [min(i, self.vocab_size - 1) for i in ids]
        return torch.tensor([ids], dtype=torch.long)

    def decode_to_text(self, token_ids: torch.Tensor) -> str:
        """将 token ids 张量解码为中文文本

        Args:
            token_ids: token ids 张量或列表

        Returns:
            解码后的字符串
        """
        # 转为 list[int]
        if isinstance(token_ids, torch.Tensor):
            try:
                ids = token_ids.detach().cpu().flatten().tolist()
            except Exception as e:
                _logger.warning("decode_to_text 执行失败: %s", e)
                return ""
        else:
            ids = list(token_ids)

        tok = self._get_tokenizer()
        if tok is None:
            # fallback：直接拼字符
            chars = []
            for i in ids:
                if 0x4E00 <= i <= 0x9FFF:  # CJK 区间
                    chars.append(chr(i))
            return "".join(chars)

        try:
            return tok.decode([int(i) for i in ids])
        except Exception as e:
            import logging
            get_logger("language_hub").debug(
                'decode 失败: %s', e)
            return ""

    def generate_text(self, start_tokens: torch.Tensor,
                      max_len: int = 50,
                      consciousness_state: Optional[torch.Tensor] = None,
                      world_state: Optional[torch.Tensor] = None,
                      return_text: bool = False):
        """根据当前认知状态或世界模型状态生成文本

        Args:
            return_text: True 时返回 (token_ids, decoded_text)，否则只返回 token_ids
        """
        generated = start_tokens

        for _ in range(max_len):
            attention_mask = torch.ones_like(generated)

            outputs = self.forward(
                generated,
                attention_mask=attention_mask,
                consciousness_state=consciousness_state,
                world_state=world_state
            )

            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)

            if next_token.item() == self.config.get('eos_token_id', 2):
                break

        if return_text:
            text = self.decode_to_text(generated)
            return generated, text
        return generated
    
    def translate_to_world_params(self, input_ids: torch.Tensor) -> torch.Tensor:
        """将语言指令转换为世界模型参数"""
        outputs = self.forward(input_ids)
        return outputs.world_params
    
    def translate_to_consciousness(self, input_ids: torch.Tensor) -> torch.Tensor:
        """将语言指令转换为认知矩阵输入"""
        outputs = self.forward(input_ids)
        return outputs.consciousness_input
    
    def describe_consciousness(self, consciousness_state: torch.Tensor, 
                               max_len: int = 30) -> torch.Tensor:
        """将认知状态转换为自然语言描述"""
        start_tokens = torch.tensor([[self.config.get('bos_token_id', 1)]])
        return self.generate_text(start_tokens, max_len, 
                                 consciousness_state=consciousness_state)
    
    def describe_world(self, world_state: torch.Tensor, max_len: int = 30) -> torch.Tensor:
        """将世界状态转换为自然语言描述"""
        start_tokens = torch.tensor([[self.config.get('bos_token_id', 1)]])
        return self.generate_text(start_tokens, max_len, world_state=world_state)
    
    def _resolve_weight_path(self) -> str:
        try:
            if WeightRegistry is None:
                raise ImportError("WeightRegistry 不可用")
            wr = WeightRegistry()
            wr.load()
            path = wr.resolve_model_path("language_hub")
            if path:
                return path
        except Exception as e:
            _logger.debug("_resolve_weight_path 执行失败: %s", e)
            import traceback; import logging
            get_logger("language_hub").debug('skip: %s', traceback.format_exc()[-120:])
        return str(WEIGHTS_DIR / "language_hub.pth")

    def save_weights(self, path: str = None):
        if path is None:
            path = self._resolve_weight_path()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"✅ 语言理解中枢权重已保存到: {path}")

    def load_weights(self, path: str = None):
        if path is None:
            path = self._resolve_weight_path()
        self.load_state_dict(torch.load(path))
        print(f"✅ 语言理解中枢权重已从: {path} 加载")

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：生成随机token序列进行掩码语言建模。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        seq_len = 16

        input_ids = torch.randint(0, self.vocab_size, (B, seq_len), device=device)
        attention_mask = torch.ones(B, seq_len, device=device)

        masked_pos = torch.randint(0, seq_len, (B, max(1, seq_len // 5)), device=device)
        masked_ids = input_ids.clone()
        for i in range(B):
            masked_ids[i, masked_pos[i]] = self.vocab_size - 1

        outputs = self.forward(masked_ids, attention_mask=attention_mask,
                               consciousness_state=cognitive_state)

        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss()
        mlm_loss = loss_fct(
            logits.view(-1, self.vocab_size),
            input_ids.view(-1)
        ) * 0.01

        total_loss = mlm_loss
        total_loss.backward()

        metrics = {
            "mlm_loss": float(mlm_loss.item()),
            "cls_norm": float(torch.norm(outputs.cls_embed).item()),
            "pipeline": "language_understanding_hub",
        }
        return metrics


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("=" * 70)
    print("🔌 Transformer 语言理解中枢")
    print("=" * 70)
    
    config = {
        'hidden_size': 512,
        'vocab_size': 32000,
        'num_heads': 8,
        'num_layers': 6,
        'ff_dim': 2048,
        'dropout': 0.1,
        'consciousness_dim': 512,
        'world_params_dim': 256,
        'bos_token_id': 1,
        'eos_token_id': 2
    }
    
    hub = LanguageUnderstandingHub(config)
    
    batch_size = 1
    seq_len = 10
    input_ids = torch.randint(0, config['vocab_size'], (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    
    consciousness_state = torch.randn(batch_size, config['consciousness_dim'])
    world_state = torch.randn(batch_size, config['world_params_dim'])
    
    print("\n📥 测试语言理解...")
    outputs = hub.forward(input_ids, attention_mask=attention_mask)
    print(f"   输入形状: {input_ids.shape}")
    print(f"   CLS向量形状: {outputs.cls_embed.shape}")
    print(f"   认知输入形状: {outputs.consciousness_input.shape}")
    print(f"   世界参数形状: {outputs.world_params.shape}")
    print("   ✅ 语言 → 意识/世界 转换完成")
    
    print("\n🔄 测试跨模态融合...")
    fused_outputs = hub.forward(input_ids, 
                                attention_mask=attention_mask,
                                consciousness_state=consciousness_state,
                                world_state=world_state)
    print(f"   融合输出形状: {fused_outputs.cls_embed.shape}")
    print("   ✅ 跨模态融合完成")
    
    print("\n🗣️ 测试文本生成...")
    start_tokens = torch.tensor([[1, 100, 200]])
    generated = hub.generate_text(start_tokens, max_len=10)
    print(f"   生成序列长度: {generated.shape[1]}")
    print("   ✅ 文本生成完成")
    
    print("\n✅ 语言理解中枢测试完成")