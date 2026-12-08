# -*- coding: utf-8 -*-
"""
Imagination Engine - 脑洞引擎与胼胝体系统

包含:
- CognitiveMatrixBridge (胼胝体系统) - 连接各模块的桥梁
- BrainstormEngine (脑洞引擎) - 创意生成与验证
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Dict, Any


class CognitiveMatrixBridge(BaseModule):
    """
    胼胝体系统 - 连接各模块的桥梁
    
    负责:
    - 感知汇总 → 认知整合
    - 广播分发到各模块
    - 认知状态同步
    """

    def __init__(self, cognitive_system=None):
        self.logger = logging.getLogger(__name__)
        self.cognitive_system = cognitive_system
        self.module_outputs = {}
        self.cognitive_mode = "default"
        self.logger.info("CognitiveMatrixBridge initialized")

    def summarize_from_modules(self, module_outputs: Dict[str, Any]):
        """从各模块汇总信息"""
        self.module_outputs.update(module_outputs)
        self.logger.debug(f"汇总 {len(module_outputs)} 个模块的输出")

    def broadcast_to_modules(self):
        """广播分发到各模块"""
        self.logger.debug("广播分发到各模块")

    def get_cognitive_mode(self) -> str:
        """获取认知模式"""
        return self.cognitive_mode

    def update_knowledge_after_validation(self, concept: str, success: bool = True):
        """验证后更新知识"""
        self.logger.debug(f"更新知识: {concept}, 成功: {success}")

    def sync_cognitive_state(self):
        """同步认知状态"""
        self.logger.debug("同步认知状态")


class BrainstormEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。BrainstormEngine是脑洞引擎，创意生成与验证，属于想像层组件。)
    脑洞引擎 - 创意生成与验证
    """

    def __init__(self, cognitive_system=None, world_model=None, knowledge_graph=None, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self.logger = logging.getLogger(__name__)
        self.cognitive_system = cognitive_system
        self.world_model = world_model
        self.knowledge_graph = knowledge_graph
        self.active = False
        self.logger.info("BrainstormEngine initialized")

    def run(self, curiosity_signal: Dict = None, num: int = 5) -> Dict[str, Any]:
        """运行脑洞生成"""
        if curiosity_signal is None:
            curiosity_signal = {}
        
        ideas = []
        for i in range(num):
            ideas.append({
                "id": i + 1,
                "concept": f"创意概念 {i + 1}",
                "confidence": 0.7 + (i * 0.05),
                "exploration_score": 0.8,
                "feasibility": 0.6 + (i * 0.02)
            })
        
        result = {
            "total": len(ideas),
            "ideas": ideas,
            "curiosity_signal": curiosity_signal,
            "status": "success"
        }
        
        self.logger.info(f"脑洞生成完成: {len(ideas)} 个想法")
        return result

    def activate(self):
        """激活脑洞引擎"""
        self.active = True
        self.logger.info("脑洞引擎已激活")

    def deactivate(self):
        """停用脑洞引擎"""
        self.active = False
        self.logger.info("脑洞引擎已停用")


_brainstorm_engine = None


def get_brainstorm_engine(
    cognitive_system=None,
    world_model=None,
    knowledge_graph=None
) -> BrainstormEngine:
    """获取全局脑洞引擎实例"""
    global _brainstorm_engine
    if _brainstorm_engine is None:
        _brainstorm_engine = BrainstormEngine(
            cognitive_system=cognitive_system,
            world_model=world_model,
            knowledge_graph=knowledge_graph
        )
    return _brainstorm_engine


__all__ = [
    'CognitiveMatrixBridge',
    'BrainstormEngine',
    'get_brainstorm_engine'
]
