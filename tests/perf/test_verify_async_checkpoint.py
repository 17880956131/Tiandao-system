# -*- coding: utf-8 -*-
"""
异步检查点保存验证
====================
验证：
1. _build_checkpoint_data 构建正确的数据结构
2. save_checkpoint_async 异步保存不阻塞
3. 后台线程正确消费队列
4. 性能统计正确记录
5. 队列满时回退到同步保存
"""
import os
import sys
import time
import tempfile
import threading
from pathlib import Path as _Path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def test_async_checkpoint_basic():
    """测试异步检查点基本功能"""
    print("\n" + "=" * 60)
    print("测试 1: 异步检查点基本功能")
    print("=" * 60)

    import torch
    import torch.nn as nn

    class MockReplay:
        def __init__(self):
            self.current_step = 42
            self._seed = 123
            self.data_dir = _Path(tempfile.mkdtemp())
            self._recent_losses = [1.0, 0.9, 0.8]
            self.log = []

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)

    from common.L2_0_tools.training.self.evolving.orchestrator.trainer import (
        SelfEvolvingOrchestratorTrainerMixin
    )

    class MockTrainer(SelfEvolvingOrchestratorTrainerMixin):
        """模拟训练器 Mixin 的最小实现"""
        def __init__(self):
            self.replay = MockReplay()
            self.model = MockModel()
            self._trainable_parts = [("model", self.model)]
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
            self.H = None
            self.scheduler = None

    trainer = MockTrainer()

    print("  初始化异步检查点...")
    trainer._init_async_checkpoint()
    assert hasattr(trainer, '_checkpoint_queue'), "应有检查点队列"
    assert hasattr(trainer, '_checkpoint_thread'), "应有检查点线程"
    assert trainer._checkpoint_queue.maxsize == 2, "队列容量应为 2"
    print("  ✓ 初始化成功")

    print("  测试 _build_checkpoint_data...")
    checkpoint = trainer._build_checkpoint_data()
    assert "step" in checkpoint, "应有 step"
    assert "modules" in checkpoint, "应有 modules"
    assert "model" in checkpoint["modules"], "应有 model 状态"
    assert checkpoint["step"] == 42, "step 应为 42"
    print("  ✓ 检查点数据结构正确")

    print("  测试 save_checkpoint_async...")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test_async.pt")
        t0 = time.perf_counter()
        result = trainer.save_checkpoint_async(ckpt_path)
        elapsed = (time.perf_counter() - t0) * 1000
        assert result is True, "异步保存应成功"
        # 入队应快速返回；首次队列分配/系统负载下可能瞬时偏高，阈值放宽至 500ms 防误报
        assert elapsed < 500, f"异步保存应快速返回，实际 {elapsed:.1f}ms"
        print(f"  ✓ 异步保存入队成功 (耗时 {elapsed:.1f}ms)")

        print("  等待后台线程完成保存...")
        time.sleep(1.0)
        assert os.path.exists(ckpt_path), "检查点文件应已生成"
        loaded = torch.load(ckpt_path, weights_only=False)
        assert loaded["step"] == 42, "加载的检查点 step 应为 42"
        print("  ✓ 后台线程保存成功，数据完整")

    print("  测试性能统计...")
    stats = trainer.get_checkpoint_stats()
    assert stats["async_saves"] >= 1, "应有异步保存记录"
    assert stats["avg_save_time_ms"] > 0, "应有平均保存时间"
    print(f"  ✓ 统计正确: async_saves={stats['async_saves']}, avg_time={stats['avg_save_time_ms']:.1f}ms")

    trainer.stop_async_checkpoint()
    print("  ✓ 异步检查点基本功能测试通过")


def test_async_fallback_on_full_queue():
    """测试队列满时回退到同步保存"""
    print("\n" + "=" * 60)
    print("测试 2: 队列满时回退到同步保存")
    print("=" * 60)

    import torch
    import torch.nn as nn

    class MockReplay:
        def __init__(self):
            self.current_step = 1
            self._seed = 1
            self.data_dir = _Path(tempfile.mkdtemp())
            self._recent_losses = []
            self.log = []

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)

    from common.L2_0_tools.training.self.evolving.orchestrator.trainer import (
        SelfEvolvingOrchestratorTrainerMixin
    )

    class MockTrainer(SelfEvolvingOrchestratorTrainerMixin):
        def __init__(self):
            self.replay = MockReplay()
            self.model = MockModel()
            self._trainable_parts = [("model", self.model)]
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
            self.H = None
            self.scheduler = None

        def _async_checkpoint_worker(self):
            # 覆盖后台线程，让它休眠不消费，模拟队列积压
            while not self._checkpoint_stop_event.is_set():
                time.sleep(0.5)

    trainer = MockTrainer()
    trainer._init_async_checkpoint()

    # 启动后台线程（但让它休眠不消费）
    trainer._checkpoint_stop_event.clear()
    trainer._checkpoint_thread = threading.Thread(
        target=trainer._async_checkpoint_worker,
        name="async-checkpoint-test",
        daemon=True,
    )
    trainer._checkpoint_thread.start()

    with tempfile.TemporaryDirectory() as tmpdir:
        print("  填满队列（后台线程不消费）...")
        for i in range(3):
            trainer.replay.current_step = i
            ckpt_path = os.path.join(tmpdir, f"test_{i}.pt")
            result = trainer.save_checkpoint_async(ckpt_path)
            print(f"    第 {i} 次: result={result}")

        stats = trainer.get_checkpoint_stats()
        print(f"  统计: async_saves={stats['async_saves']}, async_drops={stats['async_drops']}")
        assert stats["async_drops"] >= 1, "应有队列满导致的回退"
        print("  ✓ 队列满回退机制正常工作")

    trainer.stop_async_checkpoint()


def test_checkpoint_config_unified():
    """测试配置统一"""
    print("\n" + "=" * 60)
    print("测试 3: 配置统一验证")
    print("=" * 60)

    import yaml

    # P327: 配置路径优先走配置路由，路由不可用时降级为项目内相对路径（L8 不崩）
    try:
        from common.L3_0_base.config.config_router import get_config_path
        config_path = get_config_path("unified_training", required=False) \
            or os.path.join(_PROJECT_ROOT, "configs", "training", "unified_training.yaml")
    except Exception:  # noqa: BLE001 — L8
        config_path = os.path.join(_PROJECT_ROOT, "configs", "training", "unified_training.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    orch = cfg.get("orchestrator", {})
    orch_ctrl = cfg.get("orchestration", {})

    print(f"  orchestrator.save_every_steps: {'save_every_steps' in orch}")
    print(f"  orchestration.checkpoint_interval: {orch_ctrl.get('checkpoint_interval')}")
    print(f"  orchestration.async_checkpoint: {orch_ctrl.get('async_checkpoint')}")

    assert "save_every_steps" not in orch, "orchestrator 不应再有 save_every_steps"
    assert "checkpoint_interval" in orch_ctrl, "orchestration 应有 checkpoint_interval"
    assert "async_checkpoint" in orch_ctrl, "orchestration 应有 async_checkpoint"
    print("  ✓ 配置统一验证通过")


def main():
    print("=" * 60)
    print("异步检查点保存验证")
    print("=" * 60)

    test_async_checkpoint_basic()
    test_async_fallback_on_full_queue()
    test_checkpoint_config_unified()

    print("\n" + "=" * 60)
    print("所有异步检查点验证通过！")
    print("=" * 60)


if __name__ == "__main__":
    main()
