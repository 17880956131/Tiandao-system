# -*- coding: utf-8 -*-
"""[P1038/P168] P748 AMP 上下文 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- [P748 第2档] `_get_amp_context`：惰性初始化 AMPContext（复用
  train_system.amp_context.AMPContext）；权威门控 = amp_governance.yaml 的 enabled（默认关），
  enabled=false 时 autocast 为 no-op，路径与原行为完全一致（零语义变化）。

依赖：
- 运行时由宿主实例提供 self._logger（WholeBrainSystem.__init__ setup_logging）；
- AMPContext 与配置路由均在方法内局部 import，避免循环导入；
- 状态 self._amp_context 本 Mixin 懒建，不被 training_step_mixin 其余方法直接读取。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第二片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""


import logging
_logger = logging.getLogger(__name__)
class AmpContextP748Mixin:
    """P748 AMP 上下文：惰性 autocast 上下文，配置门控默认关，零行为回归。"""

    def _get_amp_context(self):
        """[P748 第2档] 惰性初始化 AMPContext（复用 train_system.amp_context.AMPContext）。

        权威门控 = configs/services/training/amp_governance.yaml 的 enabled（默认关）。
        enabled=false 时 autocast 为 no-op，路径与原行为完全一致（零语义变化）。
        """
        if not hasattr(self, '_amp_context'):
            try:
                from common.L2_0_tools.training.train_system.amp_context import AMPContext
                amp_enabled = False
                try:
                    from common.L3_0_base.config.config_router import load_yaml_config
                    _gov = load_yaml_config("amp_governance", required=False) or {}
                    amp_enabled = bool(_gov.get('enabled', False))
                except Exception as e:
                    _logger.debug("_get_amp_context 操作失败: %s", e)
                self._amp_context = AMPContext(enabled=amp_enabled)
                if amp_enabled:
                    self._logger.info("[AMP] 已启用: %s", self._amp_context.get_stats())
            except Exception:
                self._amp_context = None
        return self._amp_context
