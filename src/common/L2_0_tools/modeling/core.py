"""薄壳: modeling.core

命名桩（awaiting，非待实现）：
  - ModelBridge    仅作 infra/unified/perception/loop/modules.py 的 fallback 注册候选
                   （配置驱动优先，几乎不触发）；真实桥为 SystemModelBridge（L3
                   models_cognitive/system_model_bridge.py）与 DiffusionModelBridge。
  - ModelManagement 仅被 L5_0_core/model_management 重导出命名；真实功能由
                   register_model/get_model（L3BaseModelRegistry）与
                   ModelManagementSystem（L3 model_mgmt/management.py）提供。
不在此填充实现（避免与真实实现重复，规则F 功能查重）。
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

class ModelBridge(ToolBase): pass
class ModelManagement: pass

__all__ = ["ModelBridge","ModelManagement","ToolBase"]
