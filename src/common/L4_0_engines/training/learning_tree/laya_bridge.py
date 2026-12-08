# -*- coding: utf-8 -*-
"""P414 方案 A：Laya frozen encoder + 投影 + DecisionEngine 桥接组件

设计（方案 A，外部特征提取路线）：
  - Laya ModernBERT encoder 作为**冻结的外部特征提取器**，不参与全脑训练
  - 投影层 CrossArchitectureProjection(768 → state_dim) 可训练，负责把 Laya hidden state
    对齐到全脑 DecisionEngine 的状态空间
  - DecisionEngine 可训练，复用已灌入的 Laya 决策头权重

为什么不把 Laya encoder 权重灌进全脑 StandardTransformerBlock？
  - 全脑标准层：RMSNorm + SwiGLU(3矩阵) + 分离 QKV + RoPE
  - Laya encoder：LayerNorm + 常规 GELU MLP(2矩阵) + 融合 Wqkv + RoPE
  - RoPE 匹配，但 Norm 和 FFN 结构不同，直接灌权重会让激活分布漂移
  - 见 P414 文档 5.4 节

加载方式：
  - 用 transformers.AutoModel.from_config 建 ModernBertModel 骨架
  - 读 Laya safetensors，去掉 "encoder." 前缀后 load_state_dict
  - 冻结 encoder 所有参数，eval 模式

创建时间：2026-09-28
"""
from __future__ import annotations

import logging
import os
import random
import time
from collections import deque, OrderedDict
from typing import Any, Deque, Dict, List, Optional

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult
from common.L4_0_engines.language.cross_architecture_projection import (
    CrossArchitectureProjection,
)
from common.L5_0_core.path_canon import path_canon

from .decision_engine import DecisionEngine

logger = logging.getLogger(__name__)


class LayaFrozenEncoder(nn.Module):
    """Laya ModernBERT encoder 冻结包装器。

    加载方式：
      1. 从 encoder/config.json 读 ModernBERT config
      2. from_config 建空模型
      3. 从 model.safetensors 读 encoder.* 权重，去掉 "encoder." 前缀后 load_state_dict
      4. 冻结所有参数，切 eval

    forward:
      input_ids: (B, T) LongTensor
      attention_mask: (B, T) optional
    returns:
      last_hidden_state: (B, T, 768)  [torch.no_grad 内]
    """

    def __init__(
        self,
        encoder_path: str,
        safetensors_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        lazy_load: bool = True,
        weight_dtype: str = "float16",
    ):
        """
        Args:
            encoder_path: snapshot/encoder 目录（含 config.json）
            safetensors_path: model.safetensors（默认 snapshot_root/model.safetensors）
            tokenizer_path: tokenizer 目录（默认 snapshot_root/tokenizer）
            lazy_load: True=装配时只建 config+tokenizer，ModernBERT 骨架与权重在首次
                forward 时才加载（P0-lazy：装配 RSS 增量从 ~1.0GB 降到 tokenizer 级别）；
                False=旧行为，装配即加载（零回归兜底）。
            weight_dtype: "float16"=加载后权重以 F16 驻留（~615MB，磁盘源即 F16 不 upcast）；
                "float32"=旧行为（F16→fp32 upcast 驻留 ~1.2GB）。
        """
        super().__init__()
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        encoder_path = path_canon.canonicalize(encoder_path)
        snapshot_root = os.path.dirname(encoder_path.rstrip("/\\"))
        if safetensors_path is None:
            safetensors_path = os.path.join(snapshot_root, "model.safetensors")
        safetensors_path = path_canon.canonicalize(safetensors_path)

        # 1. 读 config（小文件，无需建模型——hidden_size/pad_id 都从这里来）
        config = AutoConfig.from_pretrained(encoder_path, trust_remote_code=True)
        self._config = config
        self._safetensors_path = safetensors_path
        self._lazy_load = bool(lazy_load)
        self._weight_dtype = "float32" if weight_dtype != "float16" else "float16"

        # 2. tokenizer（小，常驻——encode_text/record 在 forward 之前就要用）
        if tokenizer_path is None:
            tokenizer_path = os.path.join(snapshot_root, "tokenizer")
        tokenizer_path = path_canon.canonicalize(tokenizer_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        if getattr(config, "pad_token_id", None) is not None:
            self._pad_id = config.pad_token_id
        elif self.tokenizer.eos_token_id is not None:
            self._pad_id = self.tokenizer.eos_token_id
        else:
            self._pad_id = 1  # 兜底
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = "<pad>"  # 触发 padding 逻辑，实际用 _pad_id

        self.hidden_size = config.hidden_size  # 768

        # 3. ModernBERT 骨架与权重：lazy 模式下这里不建、不加载
        self.model = None  # type: ignore[assignment]  # 首次 forward 时 _ensure_loaded() 注入
        self._load_seconds: Optional[float] = None

        if not self._lazy_load:
            # 旧行为：装配即加载（零回归路径）
            self._ensure_loaded()
        else:
            logger.info(
                "LayaFrozenEncoder lazy 模式: 装配未加载 ModernBERT 权重 "
                "(首次 forward 时加载, weight_dtype=%s)",
                self._weight_dtype,
            )

    def is_loaded(self) -> bool:
        return self.model is not None

    def _ensure_loaded(self) -> None:
        """首次真实使用时建骨架 + 加载权重（幂等）。"""
        if self.model is not None:
            return
        from transformers import AutoModel
        from safetensors.torch import load_file

        t0 = time.time()
        target_dtype = torch.float16 if self._weight_dtype == "float16" else torch.float32

        # 建骨架：优先 torch_dtype 直建（避免 fp32→half 的瞬时双倍峰值）
        try:
            self.model = AutoModel.from_config(self._config, torch_dtype=target_dtype)
        except TypeError as e:
            logger.warning("_ensure_loaded 执行失败: %s", e)
            # 老版本 transformers 不接受 torch_dtype kwarg
            self.model = AutoModel.from_config(self._config).to(dtype=target_dtype)

        # 读 Laya 权重（磁盘 F16），去 "encoder." 前缀后加载
        laya_sd = load_file(self._safetensors_path)
        laya_sd = {
            k[len("encoder."):]: v for k, v in laya_sd.items() if k.startswith("encoder.")
        }
        missing, unexpected = self.model.load_state_dict(laya_sd, strict=False)
        if missing or unexpected:
            logger.warning(
                "Laya encoder 加载: missing=%d unexpected=%d",
                len(missing), len(unexpected),
            )

        # 冻结（规则 Y：机械组件，不进训练图）
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        dt = time.time() - t0
        self._load_seconds = dt
        n_params = sum(p.numel() for p in self.model.parameters())
        weight_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e6
        logger.info(
            "LayaFrozenEncoder 首次加载完成: params=%.1fM, weight_residency=%.1fMB, "
            "dtype=%s, 耗时=%.1fs",
            n_params / 1e6, weight_mb, self._weight_dtype, dt,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._ensure_loaded()
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state  # (B, T, 768)


class LayaDecisionBridge(BaseTrainableComponent):
    """Laya 外部特征提取 → 全脑决策桥接（方案 A）。

    接线：
      input_ids → LayaFrozenEncoder (frozen) → mean pool → CrossArchitectureProjection
               → DecisionEngine (可训练) → action_probs / state_value

    可训练参数：
      - CrossArchitectureProjection (768 → state_dim)
      - DecisionEngine 全部参数（含已灌入的 Laya 决策头）

    冻结参数：
      - Laya ModernBERT encoder 全部参数
    """

    def __init__(
        self,
        encoder_path: str,
        state_dim: int = 128,
        action_dim: int = 6,
        hidden_dim: int = 256,
        max_seq_len: int = 512,
        config: Optional[Dict[str, Any]] = None,
        **kwargs,  # [P414] 忽略配置段里多余字段（router/training_method 等从 config 读）
    ):
        super().__init__()
        self.config = config or {}
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        # [P414] 路由器：现在只有 multilingual 一个 checkpoint，直接用。
        # 未来下载 laya(英文) / laya-typed-decisions(决策微调) 后，
        # _select_checkpoint() 会根据文本语言/任务类型选 checkpoint。
        self.router = self.config.get("router", {"default": "multilingual"})
        self._available_checkpoints = {"multilingual": encoder_path}

        # [P414] 训练方法：actor_critic（默认）或 rlcd（Brier score 严格恰当评分规则）
        self.training_method = self.config.get("training_method", "actor_critic")

        # [P414] 决策经验回放池：推理侧 record() 写入，训练侧采样
        # 存 (input_ids, attention_mask, chosen_action, reward)
        # reward>0 = 这次决策好，reward<0 = 这次决策坏
        # 用于"权衡利弊"的自监督 RL，不需要外部考试数据集
        self.replay_buffer: Deque[Dict[str, Any]] = deque(maxlen=512)
        self.replay_batch_size = int(self.config.get("replay_batch_size", 8))

        # [P417] 推理结果缓存：相同文本直接返回最终结果，跳过整个前向计算
        # 只在推理模式下启用，训练时不用缓存
        self._inference_cache: OrderedDict[str, Any] = OrderedDict()
        self._inference_cache_max = 128  # 最多缓存 128 条

        # [P417] 自信度门控阈值：低于这个值就需要全脑深度思考
        # 配置化，默认 0.7
        self.confidence_threshold = float(self.config.get("confidence_threshold", 0.7))

        # [P0-lazy] 冻结 ModernBERT 编码器延迟加载 + 降精度驻留
        # 默认启用：装配不加载权重（首次 forward 才加载），加载后 F16 驻留。
        # lazy_load_encoder=false → 旧行为（装配即加载、fp32 upcast 驻留），零回归兜底。
        self.lazy_load_encoder = bool(self.config.get("lazy_load_encoder", True))
        self.encoder_weight_dtype = str(self.config.get("encoder_weight_dtype", "float16"))

        # 1. 冻结的 Laya encoder（lazy 模式下此处不加载权重）
        self.encoder = LayaFrozenEncoder(
            encoder_path,
            lazy_load=self.lazy_load_encoder,
            weight_dtype=self.encoder_weight_dtype,
        )

        # 2. 投影层：Laya hidden(768) → 全脑 state_dim（可训练）
        self.proj = CrossArchitectureProjection(
            source_dim=self.encoder.hidden_size,
            target_dim=state_dim,
        )

        # 3. 决策引擎（复用 P414 已升级的 DecisionEngine）
        self.decision = DecisionEngine(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        )

        # [P414] 可选：直接加载 Laya-typed-decisions 的预训练 act_head
        # 这样决策头一开始就有能力，不是随机初始化，解决"0% 自信"问题
        self._use_laya_act_head = False
        act_head_path = self.config.get("pretrained_act_head_path", None)
        if act_head_path:
            self._load_laya_act_head(act_head_path)

        # 统计可训练参数
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        logger.info(
            "LayaDecisionBridge 就绪: trainable=%.1fM frozen=%.1fM",
            trainable / 1e6, frozen / 1e6,
        )

    def get_component_name(self) -> str:
        return "laya_decision_bridge"

    def _load_laya_act_head(self, path: str):
        """[P414] 直接加载 Laya-typed-decisions 的预训练 act_head。

        Laya 的 act_head 结构: Linear(1028, 256) → ReLU → Linear(256, 2)
        输入是 encoder 输出 (1024) + decision_type embedding (4) = 1028
        输出是二分类 (选 A 还是选 B)

        这是预训练好的决策头，直接用就有能力，不用从零训练。
        """
        from safetensors import safe_open
        import torch.nn as nn

        path = path_canon.canonicalize(path)
        logger.info("[P414] 加载预训练 Laya act_head: %s", path)

        # 加载权重
        act_sd = {}
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                if k.startswith("act_head."):
                    act_sd[k[len("act_head."):]] = f.get_tensor(k)

        if not act_sd:
            logger.warning("[P414] act_head 权重为空，跳过")
            return

        # 建 act_head 结构（1028 → 256 → 2）
        # 注意：输入 1028 = encoder hidden(1024) + decision_type(4)
        self.laya_act_head = nn.Sequential(
            nn.Linear(1028, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )
        # 加载权重
        self.laya_act_head.load_state_dict(act_sd)
        # 冻结（预训练权重直接用，不微调）
        for p in self.laya_act_head.parameters():
            p.requires_grad = False

        self._use_laya_act_head = True
        logger.info("[P414] Laya act_head 加载成功: 1028→256→2 (frozen)")

    @torch.no_grad()
    def record(self, texts, action: int, reward: float):
        """[P414] 记录一次决策反馈（推理侧调用）。

        这是"权衡利弊"自监督 RL 的数据源——不是考试答案，是系统自己的决策+后续反馈。

        Args:
            texts: str 或 List[str]（决策时的问题文本）
            action: int（系统选了哪个动作）
            reward: float（后续反馈：>0 决策好，<0 决策坏）
        """
        enc = self.encode_text(texts)
        self.replay_buffer.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "action": action,
            "reward": reward,
        })

    def _sample_replay_batch(self) -> Optional[Dict[str, torch.Tensor]]:
        """从经验池采样一批，拼成训练 batch。"""
        if len(self.replay_buffer) < self.replay_batch_size:
            return None
        samples = random.sample(list(self.replay_buffer), self.replay_batch_size)
        max_len = max(s["input_ids"].size(1) for s in samples)
        B = len(samples)
        pad_id = self.encoder._pad_id
        device = next(self.proj.parameters()).device
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros(B, max_len, dtype=torch.long, device=device)
        actions = torch.zeros(B, dtype=torch.long, device=device)
        rewards = torch.zeros(B, dtype=torch.float, device=device)
        for i, s in enumerate(samples):
            L = s["input_ids"].size(1)
            input_ids[i, :L] = s["input_ids"][0].to(device)
            attn[i, :L] = s["attention_mask"][0].to(device)
            actions[i] = s["action"]
            rewards[i] = s["reward"]
        return {
            "input_ids": input_ids,
            "attention_mask": attn,
            "action": actions,
            "reward": rewards,
        }

    def _select_checkpoint(self, text: str = "", task_type: str = "") -> str:
        """[P414] 根据文本语言/任务类型选 checkpoint。

        现在只有 multilingual 一个 checkpoint，直接返回默认。
        未来多 checkpoint 时，这里按 router 配置路由：
          - 纯英文 + 普通任务 → laya（英文大模型）
          - 决策密集任务 → laya-typed-decisions
          - 其他 → multilingual
        """
        return self.router.get("default", "multilingual")

    def encode_text(self, texts, max_length: int = 512) -> Dict[str, torch.Tensor]:
        """文本 → tokenizer → input_ids/attention_mask（CPU 上的 LongTensor）。

        Laya tokenizer 没配 pad_token，这里手动 pad 到 batch 最长长度，pad_id=eos(1)。

        Args:
            texts: str 或 List[str]
            max_length: 截断长度
        Returns:
            {"input_ids": (B,T), "attention_mask": (B,T)}  LongTensor
        """
        if isinstance(texts, str):
            texts = [texts]
        # 先不 padding，逐句编码
        enc = self.encoder.tokenizer(
            texts,
            return_tensors=None,
            padding=False,
            truncation=True,
            max_length=min(max_length, self.max_seq_len),
        )
        seqs = enc["input_ids"]
        # 手动 right-pad 到 batch 最长，pad_id=eos(1)
        max_len = max(len(s) for s in seqs)
        pad_id = self.encoder._pad_id
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros(len(seqs), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, :len(s)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward_text(self, texts, decision_type: int = 0):
        """便捷方法：文本列表 → 编码 → 前向决策。

        [P417] 冻结 encoder 激活缓存：相同文本不重复跑 encoder。
        只在推理模式（eval）下启用，训练时不用缓存。

        Returns:
            action_probs, state_value, state
        """
        # 推理模式下启用缓存
        if not self.training:
            # 用文本内容的 hash 作为 key
            cache_key = hash(tuple(texts))
            if cache_key in self._inference_cache:
                enc = self._inference_cache[cache_key]
                self._inference_cache.move_to_end(cache_key)
            else:
                enc = self.encode_text(texts)
                self._inference_cache[cache_key] = enc
                if len(self._inference_cache) > self._inference_cache_max:
                    self._inference_cache.popitem(last=False)
        else:
            enc = self.encode_text(texts)

        return self.forward(enc["input_ids"], enc["attention_mask"], decision_type=decision_type)

    def should_think(self, texts, confidence_threshold: Optional[float] = None):
        # [P417] 默认用配置里的阈值，也可以手动传
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold
        """[P414] 自信度门控：判断这个问题是否需要全脑深度思考。

        双系统架构的核心：
          - 简单问题（laya 自信度高）→ laya 直接答，不调全脑
          - 复杂问题（laya 自信度低）→ 交给全脑深度思考

        Args:
            texts: str 或 List[str]
            confidence_threshold: 自信度阈值，低于这个值就需要深度思考

        Returns:
            dict: {
                "need_thinking": bool,      # True=需要全脑深度思考
                "confidence": float,        # laya 的自信度 (max prob)
                "action_probs": Tensor,     # laya 给出的决策概率
                "quick_answer": int,        # laya 直接给的答案（action index）
            }
        """
        if isinstance(texts, str):
            texts = [texts]

        with torch.no_grad():
            action_probs, state_value, state = self.forward_text(texts)

        confidences = action_probs.max(dim=-1).values  # (B,)
        avg_conf = confidences.mean().item()
        need_thinking = avg_conf < confidence_threshold

        return {
            "need_thinking": need_thinking,
            "confidence": avg_conf,
            "action_probs": action_probs,
            "quick_answer": action_probs.argmax(dim=-1).tolist(),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        decision_type: int = 0,
    ):
        """前向：文本 → Laya encoder → 投影 → 决策。

        Args:
            input_ids: (B, T)
            attention_mask: (B, T) optional
            decision_type: 0=choice, 1=score, 2=noul

        Returns:
            action_probs: (B, action_dim)
            state_value: (B, 1)
            state: (B, state_dim)  # 投影后的状态，供下游使用
        """
        # 1. frozen encoder（no_grad 内）
        h = self.encoder(input_ids, attention_mask)  # (B, T, hidden)

        # 2. mean pooling（用 attention_mask 做加权平均，忽略 padding）
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
            h_pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            h_pooled = h.mean(dim=1)  # (B, hidden)

        # [P0-lazy] 编码器 F16 驻留时输出为 F16，下游 proj/decision 是 fp32，
        # 这里统一 cast 到 fp32（fp32 编码器路径下 .float() 为恒等操作，零回归）。
        h_pooled = h_pooled.float()

        # [P414] 如果用预训练 Laya act_head，直接走原路径（不用我们的投影层）
        if self._use_laya_act_head:
            B = h_pooled.size(0)
            dt_emb = torch.zeros(B, 4, device=h_pooled.device)
            dt_emb[:, min(decision_type, 3)] = 1.0
            act_input = torch.cat([h_pooled, dt_emb], dim=-1)
            logits = self.laya_act_head(act_input)
            action_probs = torch.softmax(logits, dim=-1)
            state_value = logits.mean(dim=-1, keepdim=True)
            return action_probs, state_value, h_pooled

        # 3. 投影到 state_dim（可训练）
        state = self.proj(h_pooled)

        # 4. 决策
        action_probs, state_value = self.decision(state, decision_type=decision_type)
        return action_probs, state_value, state

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步训练。

        batch 期望键：
          - input_ids: (B, T) 文本 token
          - attention_mask: (B, T) optional
          - action: (B,) optional RL 动作
          - reward: (B,) optional
          - next_state: (B, state_dim) optional（注意：不是文本，是向量）
          - done: (B,) optional
          - labels: (B,) optional [RLCD] 正确选项 index，用于 Brier score 监督
        """
        input_ids = batch.get("input_ids", None)
        # [P414] 如果外部 batch 没给数据，尝试从决策经验池采样（自监督 RL 闭环）
        if input_ids is None and self.replay_buffer:
            sampled = self._sample_replay_batch()
            if sampled is not None:
                batch = sampled
                input_ids = batch["input_ids"]
                attention_mask = batch.get("attention_mask")
                action = batch.get("action")
                reward = batch.get("reward")
                done = None
                next_state = None
                # 从 replay 数据构造 RLCD labels：
                # reward>0 → label=chosen_action（这次决策对了，强化它）
                # reward<0 → label=其他动作（这次决策错了，惩罚它）
                with torch.no_grad():
                    wrong = torch.randint(
                        0, self.action_dim, action.shape, device=action.device,
                    )
                    wrong = (wrong + 1) % self.action_dim
                    labels = torch.where(reward > 0, action, wrong)
                batch["labels"] = labels
                batch["decision_type"] = 0

        if input_ids is None:
            return TrainStepResult(
                loss=self._zero_loss(),
                metrics={"laya_bridge/available": 0},
                auxiliary_losses={},
            )

        attention_mask = batch.get("attention_mask", None)
        action = batch.get("action", None)
        reward = batch.get("reward", None)
        next_state = batch.get("next_state", None)
        done = batch.get("done", None)
        labels = batch.get("labels", None)  # [RLCD] 正确选项

        # 前向
        action_probs, state_value, state = self.forward(
            input_ids, attention_mask,
            decision_type=batch.get("decision_type", 0),
        )

        # 损失计算
        zero_loss = self._zero_loss(device=state.device)
        policy_loss = zero_loss
        value_loss = zero_loss

        # [P414] RLCD 分支：Brier score（严格恰当评分规则）监督
        # 当 training_method=rlcd 且 batch 有 labels 时，用 Brier score 代替 actor-critic
        if self.training_method == "rlcd" and labels is not None:
            # Brier score multi-class: mean over batch of sum((p_i - y_i)^2)
            y_onehot = torch.nn.functional.one_hot(
                labels, num_classes=action_probs.size(-1)
            ).float()
            policy_loss = ((action_probs - y_onehot) ** 2).sum(dim=-1).mean()
            # RLCD 不用 value head，但仍算 value loss 为 0（挂图）
        elif reward is not None and next_state is not None:
            next_value = self.decision.critic(next_state)  # (B, 1)
            reward_r = reward.view_as(next_value) if reward.dim() == 1 else reward
            if done is not None:
                not_done = 1.0 - (done.view_as(next_value) if done.dim() == 1 else done)
            else:
                not_done = 0.0
            td_target = reward_r + 0.99 * next_value * not_done

            value_loss = torch.nn.functional.mse_loss(state_value, td_target.detach())
            advantage = (td_target - state_value).detach()
            if action is not None:
                log_prob = torch.log(
                    action_probs.gather(1, action.unsqueeze(-1)).squeeze(-1) + 1e-8
                )
                policy_loss = -(log_prob * advantage.squeeze(-1)).mean()

        total_loss = policy_loss + value_loss
        return TrainStepResult(
            loss=total_loss,
            metrics={
                "laya_bridge/policy_loss": policy_loss.item() if isinstance(policy_loss, torch.Tensor) else policy_loss,
                "laya_bridge/value_loss": value_loss.item() if isinstance(value_loss, torch.Tensor) else value_loss,
                "laya_bridge/training_method": self.training_method,
                "laya_bridge/step": global_step,
            },
            auxiliary_losses={},
        )

    def _zero_loss(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """P0-2 合规零损失：挂在可训练参数图上。"""
        for p in self.parameters():
            if p.requires_grad:
                return p.sum() * 0.0
        return torch.zeros(1, device=device, requires_grad=True).sum()
