# -*- coding: utf-8 -*-
"""
IsolationLayer (隔离层) — 隔离/记忆/梦境业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责违规实体关押、沙箱隔离、记忆管理等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: IsolationLayer）。
品牌层 systems.tianlao 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.isolation_layer.prison import TianlaoPrison


class IsolationLayerSystem(BaseBusinessSystem):
    """隔离层系统 — 隔离关押统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="isolation_layer_system", config=config)

    def _init_components(self) -> None:
        self.prison = TianlaoPrison()
        self.register_component("prison", self.prison)

    def _bind_components(self) -> None:
        pass

    def detain(self, entity_id, reason="", severity="medium"):
        """关押实体一站式入口"""
        return self.prison.detain(entity_id, reason=reason, severity=severity)

    def release(self, entity_id):
        """释放实体"""
        return self.prison.release(entity_id)

    def is_detained(self, entity_id):
        """检查是否被关押"""
        return self.prison.is_blacklisted(entity_id)


# 向后兼容别名（品牌名 → 中性名）
TianlaoSystem = IsolationLayerSystem


__all__ = [
    "TianlaoPrison",
    "IsolationLayerSystem",
    "TianlaoSystem",
]
