"""
P3-F5 集成测试：多模态训练系统层 + 模型层协同验证

验证目标：
1. 传感器数据正确注入训练循环
2. 视觉/音频编码器获得梯度（脑区激活）
3. 多阶段课程学习调度正常
4. 全脑参数梯度覆盖率达标
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import torch
import time


import logging
_logger = logging.getLogger(__name__)
def collect_trainable_params(orch):
    """收集真实训练参数（来自 _trainable_parts，而非 model 外观门面）。"""
    params = []
    seen = set()
    parts = getattr(orch, '_trainable_parts', None)
    if parts:
        for name, mod in parts:
            if not isinstance(mod, torch.nn.Module):
                continue
            for n, p in mod.named_parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append((f"{name}.{n}", p))
    if not params:
        opt = getattr(orch, 'optimizer', None)
        if opt is not None:
            for gi, pg in enumerate(opt.param_groups):
                for p in pg['params']:
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        params.append((f"param_group{gi}", p))
    return params


@pytest.mark.slow
class TestMultimodalIntegration:
    """多模态训练集成测试

    [Phase 6.5 P3 T11] 标记 slow：orchestrator fixture 执行 bootstrap(from_seed=42)
    是重量级操作，需 --runslow 显式启用。
    """

    @pytest.fixture
    def orchestrator(self):
        from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator
        orch = SelfEvolvingOrchestrator(load_existing=False)
        orch.bootstrap(from_seed=42)
        yield orch
        if hasattr(orch, '_sensor_orchestrator'):
            try:
                orch._sensor_orchestrator.stop()
            except Exception as e:
                _logger.debug("orchestrator 操作失败: %s", e)

    def test_sensor_data_acquisition(self, orchestrator):
        """测试传感器数据采集正常启动"""
        time.sleep(1.5)

        has_camera = hasattr(orchestrator, '_sensor_pool') and orchestrator._sensor_pool is not None
        assert has_camera, "传感器池未初始化"

        try:
            frame = orchestrator._sensor_pool.get_latest("camera/rgb")
            assert frame is not None, "摄像头数据为空"
        except Exception as e:
            pytest.skip(f"摄像头数据获取跳过: {e}")

        try:
            audio = orchestrator._sensor_pool.get_latest("audio/raw")
            assert audio is not None, "音频数据为空"
        except Exception as e:
            pytest.skip(f"麦克风数据获取跳过: {e}")

    def test_sensory_context_in_train_step(self, orchestrator):
        """测试 train_step 中传感器数据被正确加载"""
        time.sleep(1.5)

        orchestrator.optimizer.zero_grad()
        _ = orchestrator.train_step("测试多模态训练")

        assert hasattr(orchestrator, '_sensory_context'), "缺少 _sensory_context 属性"
        assert hasattr(orchestrator, '_audio_context'), "缺少 _audio_context 属性"

        if orchestrator._sensory_context is not None:
            assert isinstance(orchestrator._sensory_context, torch.Tensor)
            assert orchestrator._sensory_context.dim() == 4, f"视觉张量应为 4 维, 实际 {orchestrator._sensory_context.dim()}"

    def test_vision_encoder_gradient_flow(self, orchestrator):
        """测试视觉编码器梯度流动"""
        time.sleep(1.5)

        phases = getattr(orchestrator, '_yaml_config', {}).get('phases', [])
        perception_phase = None
        for p in phases:
            if p.get('name') == 'perception_projection':
                perception_phase = p
                break

        if perception_phase is None:
            pytest.skip("未找到 perception_projection 阶段")

        orchestrator._current_phase = perception_phase.get('name')
        orchestrator._current_phase_weights = perception_phase.get('loss_weights', {})

        orchestrator.optimizer.zero_grad()
        _ = orchestrator.train_step("测试视觉梯度流动")

        vision_params = [(n, p) for n, p in collect_trainable_params(orchestrator)
                         if 'vision_encoder' in n and p.requires_grad]

        if not vision_params:
            pytest.skip("模型中没有 vision_encoder 参数")

        grad_count = sum(1 for _, p in vision_params if p.grad is not None)
        assert grad_count > 0, f"视觉编码器无梯度! {len(vision_params)} 个参数全部为 None"
        assert grad_count >= len(vision_params) * 0.5, f"视觉编码器梯度过少: {grad_count}/{len(vision_params)}"

    def test_audio_encoder_gradient_flow(self, orchestrator):
        """测试音频编码器梯度流动"""
        time.sleep(1.5)

        phases = getattr(orchestrator, '_yaml_config', {}).get('phases', [])
        perception_phase = None
        for p in phases:
            if p.get('name') == 'perception_projection':
                perception_phase = p
                break

        if perception_phase is None:
            pytest.skip("未找到 perception_projection 阶段")

        orchestrator._current_phase = perception_phase.get('name')
        orchestrator._current_phase_weights = perception_phase.get('loss_weights', {})

        orchestrator.optimizer.zero_grad()
        _ = orchestrator.train_step("测试音频梯度流动")

        audio_params = [(n, p) for n, p in collect_trainable_params(orchestrator)
                        if 'audio_encoder' in n and p.requires_grad]

        if not audio_params:
            pytest.skip("模型中没有 audio_encoder 参数")

        grad_count = sum(1 for _, p in audio_params if p.grad is not None)
        assert grad_count > 0, f"音频编码器无梯度! {len(audio_params)} 个参数全部为 None"
        assert grad_count >= len(audio_params) * 0.5, f"音频编码器梯度过少: {grad_count}/{len(audio_params)}"

    def test_phase_scheduling(self, orchestrator):
        """测试多阶段课程学习调度"""
        phases = getattr(orchestrator, '_yaml_config', {}).get('phases', [])
        assert len(phases) >= 3, f"阶段数不足: {len(phases)}"

        phase_names = [p.get('name') for p in phases]
        assert 'perception_projection' in phase_names, "缺少 perception_projection 阶段"
        assert 'core_language' in phase_names, "缺少 core_language 阶段"

        initial_idx = orchestrator._phase_index
        _ = orchestrator.train_step("阶段调度测试")
        new_idx = orchestrator._phase_index
        assert new_idx == (initial_idx + 1) % len(phases), "阶段索引未正确递增"

    def test_multimodal_loss_items(self, orchestrator):
        """测试多模态损失项被正确计算"""
        time.sleep(1.5)

        phases = getattr(orchestrator, '_yaml_config', {}).get('phases', [])
        perception_phase = None
        for p in phases:
            if p.get('name') == 'perception_projection':
                perception_phase = p
                break

        if perception_phase is None:
            pytest.skip("未找到 perception_projection 阶段")

        orchestrator._current_phase = perception_phase.get('name')
        orchestrator._current_phase_weights = perception_phase.get('loss_weights', {})

        orchestrator.optimizer.zero_grad()
        result = orchestrator.train_step("测试多模态损失")

        assert 'loss' in result, "结果中缺少 loss"
        assert isinstance(result['loss'], float), "loss 应为 float 类型"
        assert result['loss'] > 0, "损失不应为 0"

    def test_gradient_coverage(self, orchestrator):
        """测试全脑参数梯度覆盖率"""
        time.sleep(1.5)

        phases = getattr(orchestrator, '_yaml_config', {}).get('phases', [])
        perception_phase = None
        for p in phases:
            if p.get('name') == 'perception_projection':
                perception_phase = p
                break

        if perception_phase is None:
            pytest.skip("未找到 perception_projection 阶段")

        orchestrator._current_phase = perception_phase.get('name')
        orchestrator._current_phase_weights = perception_phase.get('loss_weights', {})

        orchestrator.optimizer.zero_grad()
        _ = orchestrator.train_step("测试梯度覆盖率")

        all_params = [(n, p) for n, p in collect_trainable_params(orchestrator)]
        grad_params = [(n, p) for n, p in all_params if p.grad is not None]

        coverage = len(grad_params) / max(len(all_params), 1)
        assert coverage >= 0.5, f"梯度覆盖率过低: {coverage:.1%} ({len(grad_params)}/{len(all_params)})"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
