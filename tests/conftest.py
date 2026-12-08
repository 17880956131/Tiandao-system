"""pytest 配置与共享 fixtures — P2-4 Fixture 体系建设

提供:
    - sample_state: 随机状态向量
    - mini_transformer: 最小可运行 Transformer
    - mini_brain: 最小可运行全脑模型
    - temp_config: 临时配置文件
    - mock_logger: Mock 日志器
    - clean_registry: 空注册表
"""
import pytest
import sys
import os
import tempfile
import logging
from typing import Generator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# ═══ [低完整性临时目录纠偏] ═══
# 项目根被显式标记为 Low Mandatory Level（OI/CI 继承，NW 禁止向上写），venv
# 进程因此无法写入中 IL 的标准 %TEMP%（PermissionError 13）。此时任何对
# tempfile.gettempdir() 的调用都会触发 _get_default_tempdir()：它对每个候选目录
# 创建随机名探测文件验证可写性，全部失败后在 cwd（项目根）留下随机名探测残留
# （blat/tmp 垃圾）。此处不改变安全边界、也不调用 gettempdir() 做探测，直接把
# 临时目录强制指向项目内 tmp/（根目录白名单合法目录，与项目同 Low IL 可写），
# tempfile.tempdir 非 None 后 gettempdir 直接命中、不再产生候选探测文件。
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_LOCAL_TMP = os.path.join(_PROJECT_ROOT, "tmp")
os.makedirs(_LOCAL_TMP, exist_ok=True)
os.environ["TEMP"] = _LOCAL_TMP
os.environ["TMP"] = _LOCAL_TMP
tempfile.tempdir = _LOCAL_TMP

# [Phase 6.5 P3 T7] 测试环境跳过真实硬件检测，避免 PowerShell 卡住
# SelfAssemblingModel._detect_hardware() 检查此环境变量
os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")


# ═══ [Phase 6.5 P3 T5] 历史路径兼容层 ═══
# 旧路径 tiandao.foundation/engines/toolkit/core → 新路径 common.L3_0_base/L4_0_engines/L4_1_models/L2_0_tools/L5_2_services
# 使用 meta_path_finder 动态重映射，避免逐文件修改 8+ 测试文件

_LEGACY_PATH_MAP = {
    # tiandao.foundation → common.L3_0_base
    'tiandao.foundation': 'common.L3_0_base',
    'tiandao.foundation.closed_loop_orchestrator': 'common.L3_0_base.closed.loop.orchestrator',

    # tiandao.engines.agents → common.L4_0_engines.agents
    'tiandao.engines.agents.agent_integration': 'common.L4_0_engines.agents.integration',
    'tiandao.engines.agents.agent_runtime_manager': 'common.L4_0_engines.agents.runtime.manager',
    'tiandao.engines.agents.reasoners': 'common.L4_0_engines.agents.reasoners',

    # tiandao.engines.cognitive → common.L4_0_engines.cognitive
    'tiandao.engines.cognitive.mode.cognitive_mode': 'common.L4_0_engines.cognitive.mode.types',
    'tiandao.engines.cognitive.context.cognitive_context': 'common.L4_0_engines.cognitive.context.cognitive_context',
    'tiandao.engines.cognitive.strategy.unified_cognitive_strategy': 'common.L4_0_engines.cognitive.strategy.unified.cognitive.strategy',

    # tiandao.engines.modeling → common.L4_1_models
    'tiandao.engines.modeling.models.transformer.four_head_compat': 'common.L4_1_models.transformer.four.head.compat',
    'tiandao.engines.modeling.models.reinforcement_learning': 'common.L4_1_models.reinforcement_learning',
    'tiandao.engines.modeling.models.reinforcement_learning.policy_optimization': 'common.L4_1_models.reinforcement_learning.algorithms.policy_optimization',
    'tiandao.engines.modeling.models.reinforcement_learning.a2c_agent': 'common.L4_1_models.reinforcement_learning.algorithms.a2c_agent',
    'tiandao.engines.modeling.models.reinforcement_learning.hierarchical_rl': 'common.L4_1_models.reinforcement_learning.hierarchical_rl',

    # tiandao.engines.world / research → common.L4_0_engines
    'tiandao.engines.world.world_model_factory': 'common.L4_0_engines.vision.factory',
    'tiandao.engines.research.godel.godel_meta_policy': 'common.L4_0_engines.research.godel.meta.policy',

    # tiandao.toolkit → common.L2_0_tools
    'tiandao.toolkit.environment_loader': 'common.L2_0_tools.loader.environment',
    'tiandao.toolkit.policy_loader': 'common.L2_0_tools.loader.policy',
    'tiandao.toolkit.system_health': 'common.L2_0_tools.health',
    'tiandao.toolkit.laptop_optimizer': 'common.L2_0_tools.optimizer.laptop',
    'tiandao.toolkit.inference_pipeline': 'common.L2_0_tools.inference',
    'tiandao.toolkit.licensing.compliance': 'common.L2_0_tools.licensing.compliance',
    'tiandao.toolkit.agent_tool_registry': 'common.L2_0_tools.agent.tool.registry',
    'tiandao.toolkit.memmap_data_loader': 'common.L2_0_tools.memmap.data_loader',
    'tiandao.toolkit.multipack_adapter': 'common.L2_0_tools.multipack_adapter',

    # tiandao.core → common.L5_2_services
    'tiandao.core.c4_security_chain': 'common.L5_2_services.c4.security.chain',
}

# 类名变更映射（旧名 → 新名）
_LEGACY_CLASS_ALIASES = {
    'FeedbackCollector': 'FeedbackCollectorL313',
    'WorldModelFactory': 'WorldModelFactoryWorld',
    'HealthReport': 'HealthReportL210',
    'KVCache': 'KVCacheKvCache',
    'AgentToolRegistry': 'L2AgentToolRegistry',
}


_logger = logging.getLogger(__name__)
class _LegacyAliasFinder:
    """meta_path finder：拦截 tiandao.* 旧路径，重映射到 common.* 新路径"""

    def find_module(self, fullname, path=None):
        if fullname in _LEGACY_PATH_MAP:
            return self
        return None

    def load_module(self, fullname):
        if fullname in sys.modules:
            return sys.modules[fullname]

        new_path = _LEGACY_PATH_MAP.get(fullname)
        if not new_path:
            raise ModuleNotFoundError(f"No legacy alias for {fullname}")

        try:
            import importlib
            mod = importlib.import_module(new_path)
            # 注册旧路径别名
            sys.modules[fullname] = mod

            # 添加类名变更别名
            for old_name, new_name in _LEGACY_CLASS_ALIASES.items():
                if hasattr(mod, new_name) and not hasattr(mod, old_name):
                    setattr(mod, old_name, getattr(mod, new_name))

            return mod
        except Exception as e:
            import warnings
            warnings.warn(f"Legacy alias {fullname} -> {new_path} failed: {e}", ImportWarning)
            raise


# 注册 finder（最高优先级）
sys.meta_path.insert(0, _LegacyAliasFinder())


# ═══ [Phase 6.5 P3 T12] 排除伪测试脚本 ═══
# tests/perf/ 下 9 个文件是纯基准脚本（模块顶层直接执行
# SelfEvolvingOrchestrator(...) + bootstrap()），pytest collect 时导入即
# 触发完整全脑模型装配，导致全量测试卡死数分钟。它们设计为
# `python tests/perf/xxx.py` 直接运行，非 pytest 测试，故从收集排除。
# 有真实 test_ 函数的 perf 测试（test_training_perf.py 等）不受影响。
collect_ignore = [
    "perf/test_bench_train_speed.py",
    "perf/test_bench_batch_size.py",
    "perf/test_bench_optimizers.py",
    "perf/test_bench_torch_compile.py",
    "perf/test_final_combined_verify.py",
    "perf/test_full_optimization_verify.py",
    "perf/test_profile_orchestration.py",
    "perf/test_profile_train_step.py",
    "perf/test_verify_new_features.py",
    "perf/test_verify_ckpt_v3.py",
    "perf/test_quick_cpu_verify.py",
]


# 预注册 tiandao 父包为虚拟包，让 Python 能解析子路径
import types
for _pkg in ('tiandao', 'tiandao.engines', 'tiandao.engines.modeling',
             'tiandao.engines.modeling.models',
             'tiandao.engines.modeling.models.transformer',
             'tiandao.engines.cognitive', 'tiandao.engines.cognitive.mode',
             'tiandao.engines.cognitive.context', 'tiandao.engines.cognitive.strategy',
             'tiandao.engines.agents', 'tiandao.engines.world',
             'tiandao.engines.research', 'tiandao.engines.research.godel',
             'tiandao.toolkit', 'tiandao.toolkit.licensing',
             'tiandao.core', 'tiandao.runtime'):
    if _pkg not in sys.modules:
        sys.modules[_pkg] = types.ModuleType(_pkg)
        sys.modules[_pkg].__path__ = []  # 标记为包


# ═══ 基础 Fixture ═══

@pytest.fixture
def sample_state():
    """提供测试用的随机状态向量"""
    import numpy as np
    return np.random.randn(128).astype(np.float32)


@pytest.fixture
def sample_batch():
    """提供测试用的批量数据 (B, T, D)"""
    import torch
    return torch.randn(2, 16, 64)


@pytest.fixture
def temp_dir(tmp_path):
    """提供临时目录，测试结束后自动清理"""
    return tmp_path


@pytest.fixture
def temp_config(temp_dir) -> Generator[dict, None, None]:
    """提供临时配置文件"""
    import yaml
    config = {
        "brain_assembler": {
            "consciousness_reg_weight": 0.02,
            "dyn_act": {"enabled": True, "decay": 0.3},
        },
        "training": {
            "batch_size": 4,
            "learning_rate": 1e-4,
        }
    }
    config_file = temp_dir / "test_config.yaml"
    with open(config_file, 'w', encoding='utf-8') as f:
        yaml.dump(config, f)
    yield config


# ═══ 模型 Fixture ═══

@pytest.fixture
def mini_transformer():
    """最小可运行 Transformer (4 heads, 2 layers)"""
    try:
        import torch
        import torch.nn as nn

        class MiniTransformer(nn.Module):
            def __init__(self, d_model=64, n_heads=4, n_layers=2):
                super().__init__()
                self.d_model = d_model
                self.embed = nn.Linear(64, d_model)
                self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
                self.norm = nn.LayerNorm(d_model)
                self.out = nn.Linear(d_model, 64)

            def forward(self, x):
                if x.dim() == 2:
                    x = x.unsqueeze(1)
                h = self.embed(x)
                h, _ = self.attn(h, h, h)
                h = self.norm(h)
                return self.out(h.mean(dim=1))

        return MiniTransformer()
    except ImportError:
        pytest.skip("PyTorch not available")


@pytest.fixture
def mini_brain(mini_transformer):
    """最小可运行全脑模型"""
    try:
        from collections import OrderedDict
        import torch.nn as nn

        class MiniBrain(nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = mini_transformer
                self.language_center = nn.Linear(64, 128)
                self.cognitive_proj = nn.Linear(128, 32)

            def forward(self, x):
                h = self.transformer(x)
                h = self.language_center(h)
                return self.cognitive_proj(h)

            def think(self, text: str = ""):
                import torch
                dummy = torch.randn(1, 64)
                return {"output": self.forward(dummy), "eci": 0.5}

        return MiniBrain()
    except ImportError:
        pytest.skip("PyTorch not available")


# ═══ Mock Fixture ═══

@pytest.fixture
def mock_logger():
    """提供 Mock 日志器，可用于验证日志调用"""
    from unittest.mock import MagicMock
    logger = MagicMock(spec=logging.Logger)
    return logger


@pytest.fixture
def mock_registry():
    """提供 Mock 组件注册表"""
    from unittest.mock import MagicMock
    registry = MagicMock()
    registry.get_component.return_value = None
    registry.list_components.return_value = []
    return registry


@pytest.fixture
def clean_registry():
    """提供干净的组件注册表实例"""
    try:
        from whole_brain.assembler.registry import ComponentRegistry
        return ComponentRegistry(name="TestRegistry")
    except ImportError:
        pytest.skip("ComponentRegistry not available")


# ═══ 工具 Fixture ═══

@pytest.fixture
def torch_available():
    """检查 PyTorch 是否可用"""
    try:
        import torch
        return True
    except ImportError:
        pytest.skip("PyTorch not available")


@pytest.fixture
def cuda_available():
    """检查 CUDA 是否可用"""
    try:
        import torch
        if torch.cuda.is_available():
            return True
        pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not available")


# ═══ 参数化 Fixture ═══

@pytest.fixture(params=["cpu", "cuda"])
def device(request, torch_available, cuda_available):
    """提供 CPU 和 CUDA 设备参数化测试"""
    import torch
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    yield torch.device(request.param)


# ═══ 钩子 ═══

def pytest_addoption(parser):
    """注册自定义命令行选项"""
    parser.addoption("--runslow", action="store_true", default=False,
                     help="run slow tests (训练/长耗时测试)")


def pytest_configure(config):
    """pytest 启动配置"""
    # 添加自定义标记
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks integration tests")
    config.addinivalue_line("markers", "gpu: marks tests requiring GPU")


def pytest_collection_modifyitems(config, items):
    """跳过标记为 slow 的测试（除非显式启用）"""
    if not config.getoption("--runslow", default=False):
        skip_slow = pytest.mark.skip(reason="need --runslow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)


# ═══ [2026-08-14] Flask 共享 app 路由预注册 ═══
# stream_server_core.app 为全局单例，多个路由模块（mobile_ws/thoughts/user_api/
# sensor/dashboard 等）在模块级 @app.route 注册。若某测试先触发请求
# （app._got_first_request=True），后续模块再注册路由会抛
# "setup method 'route' can no longer be called"。此 fixture 在测试开始前
# 预导入全部路由模块，确保所有路由在第一个请求前完成注册（幂等，已导入跳过）。

_ROUTE_MODULES = [
    "common.L5_2_services.api.stream.server.mobile_ws",
    "common.L5_2_services.api.stream.server.thoughts",
    "common.L5_2_services.api.stream.server.user_api",
    "common.L5_2_services.api.stream.server.server_discovery",
    "common.L5_2_services.api.stream.server.dashboard",
    # sensor 的 import 链（api/servers/__init__ → stream.py → misc.py）也注册路由
    "common.L5_2_services.api.servers.sensor",
]


@pytest.fixture(autouse=True)
def _preload_flask_routes():
    """预导入全部 Flask 路由模块（首个请求前完成 @app.route 注册）"""
    import importlib

    for mod_name in _ROUTE_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception as e:
            _logger.debug("_preload_flask_routes 操作失败: %s", e)  # 模块不可用时跳过（L8），不影响其他测试
    yield
