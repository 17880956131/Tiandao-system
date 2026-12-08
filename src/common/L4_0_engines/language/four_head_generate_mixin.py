# -*- coding: utf-8 -*-
"""
FourHeadLanguageModel 生成 Mixin — P168 代码长度治理提取

从 four_head_model.py 提取：
  - recognize / reset_awareness_state / reset_all_state
  - prepare_for_inference / prepare_for_training / generate
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger("FourHeadLanguageModel")


class FourHeadGenerateMixin:
    """四头语言模型生成 Mixin：recognize + 状态重置 + 推理准备 + generate"""

    def recognize(self, input_ids: torch.Tensor,
                  prefix: Optional[torch.Tensor] = None
                  ) -> Dict[str, Any]:
        """认读/理解接口（失读症启示：认字与写字分离）

        复用 forward 主链（标准骨干 → ReadingEncoder 语义 → I头意图，
        含四头/意识调制与 P211 容错降级），对外只暴露"认读结果"，
        不参与文本生成（生成请走 generate()）。

        Args:
            input_ids: (batch, seq_len) 待认读文本
            prefix: (batch, prefix_len, d_model) 可选感知前缀（多模态上下文）

        Returns:
            dict: {recognized, semantic_vec(intent 语义), intent, confidence,
                   awareness, reading_available, degraded}
        """
        try:
            _, _, meta = self.forward(input_ids, prefix=prefix)
        except Exception as _e:  # noqa: BLE001 — L8 认读降级不 crash
            return {
                "recognized": False,
                "semantic_vec": None,
                "intent": "",
                "confidence": 0.0,
                "awareness": None,
                "reading_available": getattr(
                    getattr(self, "intent_head", None), "reading_encoder", None) is not None,
                "degraded": True,
                "error": str(_e)[:120],
            }

        info = meta.get("intent_info") or {}
        info = info if isinstance(info, dict) else {"raw": info}
        intent = (info.get("intent") or info.get("label")
                  or info.get("intent_label") or "")
        try:
            confidence = float(info.get("confidence", info.get("score", 0.0)) or 0.0)
        except (TypeError, ValueError) as e:
            logger.warning("recognize 执行失败: %s", e)
            confidence = 0.0
        return {
            "recognized": True,
            "semantic_vec": meta.get("intent_vec"),
            "intent": intent,
            "confidence": confidence,
            "awareness": meta.get("awareness_state"),
            "reading_available": getattr(
                getattr(self, "intent_head", None), "reading_encoder", None) is not None,
            "degraded": bool((meta.get("awareness_state") or {}).get("degraded")),
        }

    # ========================================================================
    # 状态管理（推理循环修复）
    # ========================================================================

    def reset_awareness_state(self):
        """重置认知意识矩阵状态（新对话/新推理请求时调用）

        修复问题：认知意识矩阵的workspace_state和_history在推理后不会自动清空，
        导致不同推理请求之间状态泄漏，推理时间不稳定。
        """
        if hasattr(self, 'awareness_matrix'):
            self.awareness_matrix.reset_state()

    def reset_all_state(self):
        """重置所有运行时状态（训练前、推理前、新对话时调用）"""
        self.reset_awareness_state()
        # 可扩展：重置其他组件的运行时状态

    def prepare_for_inference(self, reset_state: bool = True):
        """准备推理模式

        Args:
            reset_state: 是否重置认知意识矩阵状态（新对话时为True，
                        自回归生成过程中为False以保持连续状态）
        """
        self.eval()
        if reset_state:
            self.reset_awareness_state()

    def prepare_for_training(self):
        """准备训练模式"""
        self.train()
        self.reset_awareness_state()  # 训练前重置状态，避免计算图保留问题

    # ========================================================================
    # TrainableComponent接口实现
    # ========================================================================

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50, temperature: float = 0.7, top_k: int = 40,
                 eos_token_id: Optional[int] = None, pad_token_id: Optional[int] = None,
                 repetition_penalty: float = 1.0,
                 incremental: bool = False,
                 multi_source_inputs: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """生成文本（[P418] incremental=True 时走增量 KV decode + RadixCache 前缀复用）

        Args:
            input_ids: (batch, seq_len) prompt token ids
            max_new_tokens: 最大新生成 token 数
            temperature: 采样温度
            top_k: top-k 采样
            eos_token_id: 结束 token（None=从配置 train_infer_loop.inference_scheduler.eos_token_ids
                         读，字符四头模型=[3]；Qwen 系显式传 151645 或改配置清单）
            pad_token_id: 屏蔽的 padding token（默认 0）
            repetition_penalty: 重复惩罚（>1.0 抑制重复，默认 1.0 不启用）
            incremental: True → 增量 decode（每步只算 1 个 token + 累积 KV），
                         并启用 RadixCache 最长前缀复用（跨轮跳过历史重算）。
                         False（默认）→ 原朴素全量路径（零回归）。
            multi_source_inputs: [P426] 可选，全脑多源输入 {源名: (batch, dim)}
                         如 {"auditory": latent} 音频岔路接口；None=纯文本（默认）

        Returns:
            (batch, seq_len+new) 生成结果
        """
        self.eval()
        if getattr(self, "awareness_matrix", None) is not None:
            self.awareness_matrix.reset_state()
        generated = input_ids.clone()
        _repeat_count = 0
        _last_token = -1

        # [P99x] 停止符清单配置化（机械钢印）：与 ContinuousBatchScheduler 同源。
        # 原默认 1 是错的（字符词表 id=1=<unk>）；字符四头模型真 EOS=3。
        if eos_token_id is not None:
            _eos_ids = (int(eos_token_id),)
        else:
            try:
                from common.L2_0_tools.config.config_router import load_yaml_config
                _ic = (load_yaml_config("train_infer_loop", required=False) or {}).get("inference_scheduler") or {}
                _ids = _ic.get("eos_token_ids") or [3]
                _eos_ids = tuple(int(x) for x in _ids)
            except Exception as e:  # noqa: BLE001 — 配置不可读降级字符模型真 EOS
                logger.debug("generate 执行失败: %s", e)
                _eos_ids = (3,)
        _pad = pad_token_id if pad_token_id is not None else 0

        # [P418] 增量 KV 累积工具：按 (loop, layer) 拼接
        def _cat_kv(past, new):
            if past is None:
                return new
            merged = []
            for i in range(len(past)):
                row = []
                for j in range(len(past[i])):
                    pk, pv = past[i][j]
                    nk, nv = new[i][j]
                    row.append((torch.cat([pk, nk], dim=-2),
                                torch.cat([pv, nv], dim=-2)))
                merged.append(row)
            return merged

        radix = None
        if incremental and getattr(self, "_radix_cache_enabled", False):
            radix = getattr(self, "_radix_cache", None)

        with torch.no_grad():
            if incremental:
                past_kv = None
                start = 0
                if radix is not None:
                    # 最长前缀匹配：跨轮对话跳过历史重算
                    match_len, cached_kv = radix.longest_prefix_match(
                        generated[0].tolist())
                    if cached_kv is not None and match_len >= 1:
                        past_kv = cached_kv
                        start = match_len
                if start < generated.shape[1]:
                    # 首步 prefill 未命中段（或全部）
                    # [P433 修复] 命中时必须传 past_kv：新段 RoPE 从 past_len 起算、可看历史
                    #   （此前漏传 → 新 token 位置从 0 重算，命中轮输出与全量不一致）
                    logits, _, _, new_kv = self.forward(
                        generated[:, start:], past_kv=past_kv,
                        use_cache=True, return_past=True,
                        multi_source_inputs=multi_source_inputs)
                    past_kv = _cat_kv(past_kv, new_kv)
                    next_logits = logits[:, -1, :]
                else:
                    # 全命中：仅取最后 token 的 logits
                    logits, _, _, new_kv = self.forward(
                        generated[:, -1:], past_kv=past_kv,
                        use_cache=True, return_past=True,
                        multi_source_inputs=multi_source_inputs)
                    past_kv = _cat_kv(past_kv, new_kv)
                    next_logits = logits[:, -1, :]

                for _ in range(max_new_tokens):
                    next_logits = next_logits / temperature

                    # [P177-修复] 屏蔽padding token，防止模型生成全 pad
                    # [T5/P423] _pad 为原空间 id → 转子集索引再屏蔽
                    if _pad is not None:
                        _pad_idx = self._compact_map_ids(
                            torch.tensor([_pad], device=next_logits.device)).item()
                        next_logits[:, _pad_idx] = float("-inf")

                    # 重复惩罚：对已生成 token 降权
                    if repetition_penalty != 1.0 and generated.shape[1] > input_ids.shape[1]:
                        last = generated[0, input_ids.shape[1]:]
                        for t in last.tolist():
                            if next_logits[0, t] > 0:
                                next_logits[0, t] /= repetition_penalty
                            else:
                                next_logits[0, t] *= repetition_penalty

                    # Top-k采样
                    if top_k > 0:
                        top_k_vals, _ = torch.topk(next_logits, top_k)
                        next_logits[next_logits < top_k_vals[:, -1:]] = float("-inf")

                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    # [T5/P423] 子集索引 → 原空间（forward 入口只收原空间）
                    next_token = self._compact_restore(next_token)
                    generated = torch.cat([generated, next_token], dim=1)

                    # 停止条件：EOS 或连续 3 个相同 token（防止无限循环）
                    _tok = next_token.item()
                    if _tok in _eos_ids:
                        break
                    if _tok == _last_token:
                        _repeat_count += 1
                        if _repeat_count >= 3:
                            break
                    else:
                        _repeat_count = 0
                        _last_token = _tok

                    # 增量：只算新 token
                    logits, _, _, new_kv = self.forward(
                        generated[:, -1:], past_kv=past_kv,
                        use_cache=True, return_past=True,
                        multi_source_inputs=multi_source_inputs)
                    past_kv = _cat_kv(past_kv, new_kv)
                    next_logits = logits[:, -1, :]

                # 生成结束：整段 KV 存入 RadixCache（供下一轮前缀复用）
                if radix is not None and past_kv is not None:
                    try:
                        radix.insert_kv(generated[0].tolist(), past_kv)
                    except Exception as e:
                        logger.warning("generate 执行失败: %s", e)
            else:
                # 原朴素全量路径（零回归）
                for _ in range(max_new_tokens):
                    logits, _, _ = self.forward(generated, multi_source_inputs=multi_source_inputs)
                    next_logits = logits[:, -1, :] / temperature

                    # [P177-修复] 屏蔽padding token，防止模型生成全 pad
                    # [P177-修复] 屏蔽padding token，防止模型生成全 pad
                    # [T5/P423] _pad 为原空间 id → 转子集索引再屏蔽
                    if _pad is not None:
                        _pad_idx = self._compact_map_ids(
                            torch.tensor([_pad], device=next_logits.device)).item()
                        next_logits[:, _pad_idx] = float("-inf")

                    # 重复惩罚：对已生成 token 降权
                    if repetition_penalty != 1.0 and generated.shape[1] > input_ids.shape[1]:
                        last = generated[0, input_ids.shape[1]:]
                        for t in last.tolist():
                            if next_logits[0, t] > 0:
                                next_logits[0, t] /= repetition_penalty
                            else:
                                next_logits[0, t] *= repetition_penalty

                    # Top-k采样
                    if top_k > 0:
                        top_k_vals, _ = torch.topk(next_logits, top_k)
                        next_logits[next_logits < top_k_vals[:, -1:]] = float("-inf")

                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    # [T5/P423] 子集索引 → 原空间（forward 入口只收原空间）
                    next_token = self._compact_restore(next_token)
                    generated = torch.cat([generated, next_token], dim=1)

                    # 停止条件：EOS 或连续 3 个相同 token（防止无限循环）
                    _tok = next_token.item()
                    if _tok in _eos_ids:
                        break
                    if _tok == _last_token:
                        _repeat_count += 1
                        if _repeat_count >= 3:
                            break
                    else:
                        _repeat_count = 0
                        _last_token = _tok

        return generated
