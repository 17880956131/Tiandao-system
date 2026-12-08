# -*- coding: utf-8 -*-
"""
ContinuousBatchScheduler — 连续批处理推理调度器
=================================================

[P356] #8 推理引擎优化
参考 vLLM/SGLang 的 continuous batching 设计，适配训练推理一体架构。

核心设计（vLLM 思路简化版）：
  1. 请求队列：外部调用 submit() 提交推理请求，不立即执行
  2. 迭代级调度：每次调度步对所有活跃请求各 decode 一个 token
  3. KV cache 块池：预分配固定大小 KV 块，请求动态申请/释放
  4. 前缀复用：相同 prompt 前缀共享 KV（复用现有 RadixKvCacheAdapter）
  5. 配置驱动：batch_size/max_seq_len/kv_blocks 全部从 yaml 读

与 vLLM 的区别：
  - vLLM 服务端持续运行，我们在 train-infer loop 中周期性触发
  - vLLM 用 PagedAttention 分页，我们用简化块池（16GB 单机够用）
  - 不做跨请求并行的复杂调度，只做 batch 聚合

配置（unified_training.yaml: inference_scheduler）：
  enabled: true
  max_batch_size: 4          # 最多同时批处理多少请求
  max_seq_len: 256
  kv_block_size: 16          # KV 块大小（token 数）
  kv_num_blocks: 64          # 总 KV 块数
  max_queue_size: 32
  temperature: 0.8
  top_k: 50
  max_new_tokens: 64

创建时间：2026-09-20
"""
from __future__ import annotations

import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("InferenceScheduler")


@dataclass
class InferenceRequest:
    """单个推理请求"""
    request_id: str
    prompt_ids: torch.Tensor          # [1, seq_len]
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 50
    # 运行时状态
    generated_ids: torch.Tensor = field(default=None)  # [1, total_len]
    kv_block_start: int = -1          # 在 KV 块池中的起始块
    num_tokens: int = 0               # 已生成 token 数
    finished: bool = False
    finish_reason: str = ""
    submit_time: float = field(default_factory=time.time)
    # [P99x] 连续同 token 熔断兜底运行时状态（与 four_head_generate_mixin 同口径）
    last_token: int = -1
    repeat_count: int = 0
    # [P998 停止判据] 验算回调提前停止时的得分（get_result 带出，供选优参考）
    verify_stop_score: float = -1.0


class KVBlockPool:
    """简化 KV 块池（vLLM PagedAttention 的简化版）

    预分配 num_blocks 个 KV 块，每块存 block_size 个 token 的 K/V。
    请求动态申请块，完成后释放。
    """

    def __init__(self, num_blocks: int = 64, block_size: int = 16,
                 num_layers: int = 4, num_heads: int = 4, head_dim: int = 64,
                 device: str = "cpu"):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.num_layers = num_layers
        self.device = device

        # 预分配 KV 块：[num_blocks, num_layers, num_heads, block_size, head_dim]
        # 实际实现用 lazy allocation（按需分配）
        self._free_blocks: Deque[int] = deque(range(num_blocks))
        self._allocated: Dict[str, List[int]] = {}  # request_id -> block indices

        logger.info(
            "[P356] KVBlockPool: %d blocks × %d tokens = %d tokens total",
            num_blocks, block_size, num_blocks * block_size,
        )

    def allocate(self, request_id: str, num_tokens: int) -> int:
        """为请求分配足够存 num_tokens 的块，返回起始块索引"""
        needed = (num_tokens + self.block_size - 1) // self.block_size
        if len(self._free_blocks) < needed:
            return -1  # 内存不足

        blocks = []
        for _ in range(needed):
            blocks.append(self._free_blocks.popleft())

        self._allocated[request_id] = blocks
        return blocks[0]

    def extend(self, request_id: str, additional_tokens: int) -> bool:
        """扩展请求的块（生成超过原分配时）"""
        if request_id not in self._allocated:
            return False
        current = self._allocated[request_id]
        current_slots = len(current) * self.block_size
        needed_slots = current_slots + additional_tokens
        needed_blocks = (needed_slots + self.block_size - 1) // self.block_size
        while len(current) < needed_blocks:
            if not self._free_blocks:
                return False
            current.append(self._free_blocks.popleft())
        return True

    def free(self, request_id: str):
        """释放请求的所有块"""
        if request_id in self._allocated:
            blocks = self._allocated.pop(request_id)
            for b in blocks:
                self._free_blocks.append(b)

    @property
    def free_blocks(self) -> int:
        return len(self._free_blocks)


class ContinuousBatchScheduler:
    """连续批处理推理调度器

    用法：
        scheduler = ContinuousBatchScheduler(model, config)
        rid = scheduler.submit(prompt_ids, max_new_tokens=64)
        result = scheduler.wait_for(rid)  # 阻塞等待
        # 或在 train loop 中周期性 scheduler.step() 推进所有请求
    """

    def __init__(self, model: torch.nn.Module, config: Optional[Dict[str, Any]] = None):
        self.model = model
        cfg = config or {}
        infer_cfg = cfg.get("inference_scheduler", {})

        self.enabled: bool = bool(infer_cfg.get("enabled", True))
        self.max_batch_size: int = int(infer_cfg.get("max_batch_size", 4))
        self.max_seq_len: int = int(infer_cfg.get("max_seq_len", 256))
        self.max_new_tokens: int = int(infer_cfg.get("max_new_tokens", 64))
        self.temperature: float = float(infer_cfg.get("temperature", 0.8))
        self.top_k: int = int(infer_cfg.get("top_k", 50))
        self.max_queue: int = int(infer_cfg.get("max_queue_size", 32))
        # [P99x] 停止符清单配置化（机械钢印）：原硬编码 id==2 判 EOS，字符词表
        # id=2 实为 <bos>、真 EOS=3；此处改读配置清单做成员判断。
        self.eos_token_ids: List[int] = [int(x) for x in infer_cfg.get("eos_token_ids", [3])]
        # 连续同 token 熔断阈值（与 four_head_generate_mixin 同口径=3，钢印）
        self.repeat_fuse_count: int = 3
        # [P998 停止判据 2026-11-05] 验算回调钩子（机械钢印，默认 None=不启用零行为变化）：
        # 引擎 _verified_submit 注入闭包后，生成循环每 stop_check_every 个新 token 调用
        # 一次；回调返回 (stop: bool, score: float)，stop=True 时以
        # finish_reason="verifier_stop" 提前终止（"算够就停"，省 token→省 KV→省内存）。
        self.verifier_callback: Optional[Any] = None
        self.stop_check_every: int = 8
        self.stop_score_threshold: float = 0.8

        # KV 块池
        self.kv_pool = KVBlockPool(
            num_blocks=int(infer_cfg.get("kv_num_blocks", 64)),
            block_size=int(infer_cfg.get("kv_block_size", 16)),
            device=next(model.parameters()).device if list(model.parameters()) else "cpu",
        )

        # 请求队列
        self._pending: Deque[InferenceRequest] = deque()   # 待调度
        self._active: Dict[str, InferenceRequest] = {}      # 正在 decode
        self._finished: Dict[str, InferenceRequest] = {}    # 已完成

        self._total_processed = 0
        self._total_tokens = 0

        # [P453] KV 量化配置感知：本块池仅做块索引记账（无 KV 张量），
        # 实际 KV cache 由模型 lm_forward 内部管理（four_head 用 radix 前缀
        # 缓存），量化由 four_head 创建 KV 时读 kv_quant 配置生效。
        self.kv_quant = None
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            self.kv_quant = (load_yaml_config("unified_training") or {}).get("kv_quant")
        except Exception as e:  # noqa: BLE001
            logger.warning("__init__ 执行失败: %s", e)
            self.kv_quant = None
        if self.kv_quant and self.kv_quant.get("enabled"):
            logger.info("[P453] KV 量化已启用 (mode=%s, bits=%s)",
                        self.kv_quant.get("mode"), self.kv_quant.get("bits"))

        if self.enabled:
            logger.info(
                "[P356] ContinuousBatchScheduler: max_batch=%d, kv_blocks=%d, queue=%d",
                self.max_batch_size, self.kv_pool.num_blocks, self.max_queue,
            )

        # [P87x 基因式预留] 推理算子后端装配（DeepInfer 对照——FlashMLA/DeepGEMM/DeepEP 契约
        # 已挂载，当前硬件恒 std；未来硬件到位+实现注册自动激活，无需改调度器）
        try:
            from common.L2_0_tools.hardware.kernel_backend import get_kernel_backend
            self.kernel_backend = get_kernel_backend(infer_cfg)
            _ks = self.kernel_backend.get_status()
            logger.info("[KBackend] 调度器内核后端=%s 提示=%s", _ks.get("active"), _ks.get("note"))
        except Exception as e:  # noqa: BLE001
            self.kernel_backend = None
            logger.warning("[KBackend] 调度器后端装配失败(降级不影响推理): %s", e)

    def submit(self, prompt_ids: torch.Tensor,
               max_new_tokens: Optional[int] = None,
               temperature: Optional[float] = None,
               top_k: Optional[int] = None) -> str:
        """提交推理请求（非阻塞），返回 request_id"""
        if len(self._pending) >= self.max_queue:
            # 队列满，丢弃最老的
            old = self._pending.popleft()
            logger.warning("[P356] 队列满，丢弃旧请求 %s", old.request_id)

        rid = uuid.uuid4().hex[:8]
        req = InferenceRequest(
            request_id=rid,
            prompt_ids=prompt_ids,
            generated_ids=prompt_ids.clone(),
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            temperature=temperature or self.temperature,
            top_k=top_k or self.top_k,
        )
        self._pending.append(req)
        logger.debug("[P356] 请求 %s 入队 (队列=%d)", rid, len(self._pending))
        return rid

    def step(self) -> Dict[str, Any]:
        """调度一步：将 pending 装入 active，对 active 各 decode 一个 token

        在 train-infer loop 中周期性调用。
        返回本步统计。
        """
        stats = {"batched": 0, "completed": 0, "tokens": 0}

        if not self.enabled:
            return stats

        # 1. 从 pending 装入 active（受 max_batch_size 限制）
        while self._pending and len(self._active) < self.max_batch_size:
            req = self._pending.popleft()
            # 申请 KV 块
            start_block = self.kv_pool.allocate(req.request_id, req.prompt_ids.shape[-1])
            if start_block < 0:
                # KV 池满，重新入队
                self._pending.appendleft(req)
                break
            req.kv_block_start = start_block
            req.num_tokens = req.prompt_ids.shape[-1]
            self._active[req.request_id] = req
            stats["batched"] += 1

        if not self._active:
            return stats

        # 2. 对所有 active 请求批量前向，各 decode 一个 token
        #    （简化实现：逐个 decode，未来可改为 batch 前向）
        for rid in list(self._active.keys()):
            req = self._active[rid]
            if req.finished:
                continue

            # 检查长度限制
            if req.generated_ids.shape[-1] >= self.max_seq_len:
                req.finished = True
                req.finish_reason = "length"
                self._finish_request(req)
                stats["completed"] += 1
                continue

            # 调模型前向（单请求，KV cache 已由模型内部管理）
            try:
                with torch.no_grad():
                    # 取最后一个 token 做增量前向
                    last_token = req.generated_ids[:, -1:]
                    result = self.model.lm_forward(
                        last_token if req.num_tokens > 1 else req.generated_ids,
                        use_cache=True,
                    )
                    logits = result[0] if isinstance(result, tuple) else result
                    next_logits = logits[:, -1, :] / max(req.temperature, 1e-3)

                    # top_k 过滤
                    if req.top_k > 0:
                        topk_vals, topk_idx = torch.topk(
                            next_logits, min(req.top_k, next_logits.size(-1)))
                        mask = torch.full_like(next_logits, float('-inf'))
                        mask.scatter_(-1, topk_idx, topk_vals)
                        next_logits = mask

                    probs = torch.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                    req.generated_ids = torch.cat([req.generated_ids, next_token], dim=1)
                    req.num_tokens += 1
                    stats["tokens"] += 1

                    # [P99x] 停止判定（机械钢印）：配置化停止符清单成员判断
                    _tok = next_token.item()
                    if _tok in self.eos_token_ids:
                        req.finished = True
                        req.finish_reason = "eos"
                    elif req.num_tokens >= req.max_new_tokens + req.prompt_ids.shape[-1]:
                        req.finished = True
                        req.finish_reason = "max_tokens"
                    else:
                        # 连续同 token 熔断兜底（与 four_head_generate_mixin 同口径，
                        # 防退化重复死循环——EOS 未命中时的第二道停止闸）
                        if _tok == req.last_token:
                            req.repeat_count += 1
                            if req.repeat_count >= self.repeat_fuse_count:
                                req.finished = True
                                req.finish_reason = "repeat"
                        else:
                            req.repeat_count = 0
                            req.last_token = _tok
                    # [P998 停止判据] 验算回调提前停止（"算够就停"，第四道停止闸）：
                    # 已装配回调时，每 stop_check_every 个新 token 验算一次当前序列，
                    # 得分>=阈值即以 finish_reason="verifier_stop" 提前终止——
                    # 省 token→省 KV Cache→省内存（机制验证见 tmp/verify_stop_experiment）。
                    # 回调由引擎 _verified_submit 注入，调度器不感知验算器实现（分层）。
                    if not req.finished and self.verifier_callback is not None:
                        gen_tokens = req.num_tokens - req.prompt_ids.shape[-1]
                        if gen_tokens >= 1 and gen_tokens % self.stop_check_every == 0:
                            try:
                                _stop, _score = self.verifier_callback(req.generated_ids)
                                req.verify_stop_score = float(_score)
                                if _stop:
                                    req.finished = True
                                    req.finish_reason = "verifier_stop"
                            except Exception as e:  # noqa: BLE001 — 回调异常不阻断生成
                                logger.warning("[P998] 验算停止回调异常(忽略继续): %s", e)
                    if req.finished:
                        self._finish_request(req)
                        stats["completed"] += 1

            except Exception as e:
                logger.warning("[P356] 请求 %s 前向失败: %s", rid, e)
                req.finished = True
                req.finish_reason = "error"
                self._finish_request(req)
                stats["completed"] += 1

        self._total_processed += stats["completed"]
        self._total_tokens += stats["tokens"]
        return stats

    def _finish_request(self, req: InferenceRequest):
        """完成请求：释放 KV 块，移入 finished"""
        self.kv_pool.free(req.request_id)
        self._active.pop(req.request_id, None)
        self._finished[req.request_id] = req

    def get_result(self, request_id: str) -> Optional[Dict[str, Any]]:
        """获取已完成请求的结果"""
        req = self._finished.get(request_id)
        if req is None:
            return None
        return {
            "request_id": request_id,
            "token_ids": req.generated_ids[0].tolist(),
            "num_tokens": req.num_tokens,
            "finish_reason": req.finish_reason,
            "latency": time.time() - req.submit_time,
            "verify_stop_score": req.verify_stop_score,  # [P998] 验算提前停止得分（未启用/未触发=-1）
        }

    def wait_for(self, request_id: str, timeout: float = 30.0,
                 poll_interval: float = 0.1) -> Optional[Dict[str, Any]]:
        """阻塞等待请求完成（外部调用方使用）"""
        start = time.time()
        while time.time() - start < timeout:
            if request_id in self._finished:
                return self.get_result(request_id)
            # 主动 step 推进
            self.step()
            time.sleep(poll_interval)
        # 超时
        if request_id in self._active:
            self._active[request_id].finished = True
            self._active[request_id].finish_reason = "timeout"
            self._finish_request(self._active[request_id])
        return self.get_result(request_id)

    def get_status(self) -> Dict[str, Any]:
        """调度器状态（监控用）"""
        return {
            "enabled": self.enabled,
            "pending": len(self._pending),
            "active": len(self._active),
            "finished": len(self._finished),
            "kv_free_blocks": self.kv_pool.free_blocks,
            "total_processed": self._total_processed,
            "total_tokens": self._total_tokens,
        }
