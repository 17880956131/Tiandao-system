# -*- coding: utf-8 -*-
"""
认知矩阵 - 依赖初始化
"""
import logging
from common.L1_0_definitions.strict_init import handle_init_error
_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L5_0_core.model_management.model_factory import ModelManager
except ImportError as e:
    _logger.debug("initialization 执行失败: %s", e)
    ModelManager = None

def init_dependencies(instance):
    """初始化认知矩阵的所有依赖"""
    try:
        if ModelManager is None:
            raise ImportError("ModelManager 不可用")
        instance.model_manager = ModelManager()
    except Exception as e:  # noqa: BLE001
        handle_init_error("matrix_initialization", e, logger=_logger)
        print(f"警告: 模型管理器初始化失败: {e}")

    try:
        from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import TimeAxis
        instance.time_axis = TimeAxis(capacity=100, state_dim=256, decay=0.95)
    except Exception as e:  # noqa: BLE001
        handle_init_error("matrix_initialization", e, logger=_logger)
        print(f"警告: 时间轴初始化失败: {e}")

    try:
        from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import SpatialGrid
        instance.spatial_grid = SpatialGrid(cell_size=1.0, grid_size=100, embed_dim=64)
    except Exception as e:  # noqa: BLE001
        handle_init_error("matrix_initialization", e, logger=_logger)
        print(f"警告: 空间网格初始化失败: {e}")

    try:
        from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import EpisodicMemory
        instance.episodic_memory = EpisodicMemory(capacity=1000, state_dim=256)
    except Exception as e:  # noqa: BLE001
        handle_init_error("matrix_initialization", e, logger=_logger)
        print(f"警告: 事件记忆初始化失败: {e}")

    try:
        from common.L3_0_base.models_cognitive.markov_chain import create_markov_chain_integration
        instance.markov_chain_integration = create_markov_chain_integration()
    except Exception as e:  # noqa: BLE001
        handle_init_error("matrix_initialization", e, logger=_logger)
        print(f"警告: 马尔可夫链初始化失败: {e}")

