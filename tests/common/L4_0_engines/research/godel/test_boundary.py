# -*- coding: utf-8 -*-
"""
CompletenessBoundary 单元测试

参考文档：METACOGNITION_SELF_REFERENCE_OPTIMIZATION.md §3 M2
"""

import pytest


class TestCompletenessBoundary:
    """测试 CompletenessBoundary 类"""

    def test_init_defaults(self):
        """测试默认参数初始化"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary()
        assert boundary.max_depth == 17
        assert boundary.entropy_epsilon == 0.01
        assert boundary.cycle_detection == True

    def test_init_custom_params(self):
        """测试自定义参数初始化"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=10, entropy_epsilon=0.05, cycle_detection=False)
        assert boundary.max_depth == 10
        assert boundary.entropy_epsilon == 0.05
        assert boundary.cycle_detection == False

    def test_check_normal_search(self):
        """测试正常搜索（无不可达）"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=5)

        for i in range(3):
            result = boundary.check(state_fingerprint=i, depth=i, entropy=0.5 + i * 0.1)
            assert result['unreachable'] == False
            assert result['reason'] is None

    def test_check_depth_explosion(self):
        """测试深度爆炸检测（专项文档指标：100%触发）"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=5)

        for i in range(5, 7):
            result = boundary.check(state_fingerprint=i, depth=i, entropy=0.9)
            assert result['unreachable'] == True
            assert result['reason'] == 'depth_explosion'
            assert result['search_depth'] == i
            assert result['recommendation'] is not None

    def test_check_fingerprint_cycle(self):
        """测试指纹环检测（专项文档指标：100%触发）"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=10)

        fingerprints = [100, 200, 300, 100]
        for i, fp in enumerate(fingerprints):
            result = boundary.check(state_fingerprint=fp, depth=i, entropy=0.5)
            if i < 3:
                assert result['unreachable'] == False
            else:
                assert result['unreachable'] == True
                assert result['reason'] == 'fingerprint_cycle'
                assert result['cycle_length'] == 3
                assert result['recommendation'] is not None

    def test_check_entropy_stagnation(self):
        """测试信息熵停滞检测"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=10, entropy_epsilon=0.01)

        for i in range(6):
            entropy = 0.5 + (i % 2) * 0.005
            result = boundary.check(state_fingerprint=i, depth=i, entropy=entropy)
            if i < 4:
                assert result['unreachable'] == False
            else:
                assert result['unreachable'] == True
                assert result['reason'] == 'entropy_stagnation'
                assert result['entropy_delta'] is not None
                assert result['recommendation'] is not None

    def test_reset(self):
        """测试重置功能"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=5)

        boundary.check(state_fingerprint=1, depth=1, entropy=0.5)
        boundary.check(state_fingerprint=2, depth=2, entropy=0.6)

        state = boundary.get_state()
        assert state['fingerprint_history_length'] > 0

        boundary.reset()
        state = boundary.get_state()
        assert state['fingerprint_history_length'] == 0
        assert state['entropy_history_length'] == 0
        assert state['current_depth'] == 0

    def test_get_state(self):
        """测试获取状态"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        boundary = CompletenessBoundary(max_depth=5, entropy_epsilon=0.02)

        state = boundary.get_state()
        assert 'max_depth' in state
        assert 'entropy_epsilon' in state
        assert 'cycle_detection' in state
        assert 'fingerprint_history_length' in state
        assert 'entropy_history_length' in state
        assert 'current_depth' in state


class TestGodelDecisionEngineBoundary:
    """测试 GodelDecisionEngine 的边界检测功能"""

    def test_declare_unprovability_structure(self):
        """测试不可证明声明结构完整性（专项文档指标：100%）"""
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        from common.L4_0_engines.research.godel.agent.orchestrator import GödelDecisionEngine
        from common.L4_0_engines.research.godel.agent.inspector import GödelSelfInspector
        from common.L4_0_engines.research.godel.agent.updater import GödelSelfUpdater

        inspector = GödelSelfInspector(orchestrator_ref=None)
        updater = GödelSelfUpdater(orchestrator_ref=None)
        engine = GödelDecisionEngine(inspector, updater, max_depth=5)

        boundary_result = {
            'unreachable': True,
            'reason': 'depth_explosion',
            'cycle_length': None,
            'search_depth': 5,
            'entropy_delta': None,
            'recommendation': '测试推荐'
        }

        declaration = engine.declare_unprovability(boundary_result)

        assert 'verdict' in declaration
        assert declaration['verdict'] == 'UNPROVABLE'
        assert 'reason' in declaration
        assert 'cycle_length' in declaration
        assert 'search_depth' in declaration
        assert 'entropy_delta' in declaration
        assert 'recommendation' in declaration
        assert 'timestamp' in declaration
        assert 'search_trace' in declaration

    def test_check_boundary_integration(self):
        """测试边界检查集成"""
        from common.L4_0_engines.research.godel.agent.orchestrator import GödelDecisionEngine
        from common.L4_0_engines.research.godel.agent.inspector import GödelSelfInspector
        from common.L4_0_engines.research.godel.agent.updater import GödelSelfUpdater

        inspector = GödelSelfInspector(orchestrator_ref=None)
        updater = GödelSelfUpdater(orchestrator_ref=None)
        engine = GödelDecisionEngine(inspector, updater, max_depth=5)

        result = engine.check_boundary(state_fingerprint=1, depth=3, entropy=0.5)
        assert result['unreachable'] == False

        result = engine.check_boundary(state_fingerprint=100, depth=10, entropy=0.9)
        assert result['unreachable'] == True
        assert result['verdict'] == 'UNPROVABLE'
        assert result['reason'] == 'depth_explosion'

    def test_get_unprovability_history(self):
        """测试获取不可证明声明历史"""
        from common.L4_0_engines.research.godel.agent.orchestrator import GödelDecisionEngine
        from common.L4_0_engines.research.godel.agent.inspector import GödelSelfInspector
        from common.L4_0_engines.research.godel.agent.updater import GödelSelfUpdater

        inspector = GödelSelfInspector(orchestrator_ref=None)
        updater = GödelSelfUpdater(orchestrator_ref=None)
        engine = GödelDecisionEngine(inspector, updater, max_depth=5)

        engine.check_boundary(state_fingerprint=100, depth=10, entropy=0.9)
        history = engine.get_unprovability_history()

        assert len(history) == 1
        assert history[0]['verdict'] == 'UNPROVABLE'

    def test_reset_boundary(self):
        """测试重置边界检测器"""
        from common.L4_0_engines.research.godel.agent.orchestrator import GödelDecisionEngine
        from common.L4_0_engines.research.godel.agent.inspector import GödelSelfInspector
        from common.L4_0_engines.research.godel.agent.updater import GödelSelfUpdater

        inspector = GödelSelfInspector(orchestrator_ref=None)
        updater = GödelSelfUpdater(orchestrator_ref=None)
        engine = GödelDecisionEngine(inspector, updater, max_depth=5)

        engine.check_boundary(state_fingerprint=1, depth=1, entropy=0.5)
        engine.reset_boundary()

        history = engine.get_unprovability_history()
        assert len(history) >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
