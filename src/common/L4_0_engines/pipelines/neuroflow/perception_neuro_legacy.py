# -*- coding: utf-8 -*-
"""感知网关神经接口适配（TianInterfaceWang 历史名保留，登记不删的废弃桩）

[2026-07-31 阶段6] 架构-品牌分离:
  NeuroTianwang / NeuroVisualState 从品牌层动态加载,
  不硬编码品牌路径。
"""


import importlib
import logging

from common.L1_0_definitions.brand import get_c4_brand_path

logger = logging.getLogger(__name__)


def _load_perception_neuro():
    path = get_c4_brand_path("PerceptionGateway")
    if not path:
        logger.warning("PerceptionGateway brand_path 未配置")
        return None, None
    try:
        mod = importlib.import_module(f"{path}.neuro")
        tianwang = getattr(mod, "NeuroTianwang", None)
        visual_state = getattr(mod, "NeuroVisualState", None)
        return tianwang, visual_state
    except ImportError as e:
        logger.debug("_load_perception_neuro 执行失败: %s", e)
        logger.warning("PerceptionGateway neuro not available at %s", path)
        return None, None


NeuroTianwang, NeuroVisualState = _load_perception_neuro()


# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class TianInterfaceWang: pass
class TianVisualAlign: pass
class TianWangBridge: pass
class TianPipeline: pass
class TianLoop: pass

__all__ = [
    "TianInterfaceWang", "NeuroTianwang", "NeuroVisualState",
    "TianVisualAlign", "TianWangBridge", "TianPipeline", "TianLoop",
]
