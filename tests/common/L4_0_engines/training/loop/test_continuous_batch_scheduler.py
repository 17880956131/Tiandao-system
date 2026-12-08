# -*- coding: utf-8 -*-
"""连续批处理推理调度器回归测试（P565 下沉，2026-10-08）

覆盖 ContinuousBatchScheduler 活性链核心：
  - 请求入队 → 迭代级 step() 聚合解码 → 完成出队（max_tokens / eos）
  - 真实生成 token（非空运行）
  - TrainInferenceLoopEngine 装配入口（_get_inference_scheduler）
"""
import torch
import pytest

from common.L4_0_engines.training.loop.continuous_batch_scheduler import (
    ContinuousBatchScheduler,
)


class _MockModel(torch.nn.Module):
    """最小 lm_forward 模型：返回确定形状 logits（B, T, 64）"""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(64, 32))

    def lm_forward(self, ids, use_cache=True):
        B, T = ids.shape
        return torch.randn(B, T, 64)


def _make_scheduler(max_new_tokens=4):
    m = _MockModel()
    return ContinuousBatchScheduler(m, {"inference_scheduler": {
        "enabled": True, "max_batch_size": 2, "max_seq_len": 8,
        "max_new_tokens": max_new_tokens, "kv_num_blocks": 16,
        "kv_block_size": 8}})


def test_submit_and_complete_two_requests():
    """两个请求提交 → 多轮 step → 全部完成且生成真实 token"""
    sched = _make_scheduler()
    prompt = torch.tensor([[1, 2, 3, 4]])
    rid1 = sched.submit(prompt)
    rid2 = sched.submit(prompt)
    assert rid1 != rid2, "request_id 必须唯一"

    for _ in range(12):
        sched.step()

    r1 = sched.get_result(rid1)
    r2 = sched.get_result(rid2)
    assert r1 is not None and r2 is not None, "两个请求都应完成"
    assert r1["finish_reason"] in ("max_tokens", "eos")
    assert len(r1["token_ids"]) > len(prompt[0]), "必须生成新 token（非空运行）"
    assert sched._total_tokens > 0, "调度器必须真实产出 token"
    assert sched._total_processed >= 1, "调度器必须完成请求"


def test_queue_empty_step_is_noop():
    """空队列 step() 不崩溃（装配级待命语义）"""
    sched = _make_scheduler()
    for _ in range(3):
        sched.step()  # 空队列安全
    assert sched._total_tokens == 0


def test_engine_assembly_entry():
    """TrainInferenceLoopEngine 装配入口存在（_get_inference_scheduler）"""
    from common.L4_0_engines.training.loop.train_inference_loop_engine import (
        TrainInferenceLoopEngine,
    )
    assert hasattr(TrainInferenceLoopEngine, "_get_inference_scheduler"), (
        "推理循环引擎必须提供调度器惰性装配入口")
    assert hasattr(TrainInferenceLoopEngine, "submit_inference"), (
        "推理循环引擎必须提供 submit_inference 消费入口")
