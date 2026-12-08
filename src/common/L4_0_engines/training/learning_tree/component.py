# -*- coding: utf-8 -*-
"""
学习树组件 - 统筹所有学习方法

架构定位：
  全脑模型的"学习中枢"，统筹所有学习方法：
  1. 感知学习（自监督 + 好奇心驱动）
  2. 预测学习（世界模型 + 想象引擎）
  3. 决策学习（强化学习 + 认知策略）
  4. 巩固学习（做梦调度 + 睡眠巩固）
  5. 创造学习（因果推理 + 创造力增强）

学习阶段自动调度：根据 loss 和时间自动切换学习阶段

创建时间：2026-09-28
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger(__name__)


class LearningTree(BaseTrainableComponent):
    """学习树 - 统筹所有学习方法"""
    
    # 学习阶段定义
    PHASES = [
        "perception",      # 感知学习
        "prediction",     # 预测学习
        "decision",        # 决策学习
        "consolidation",  # 巩固学习
        "creativity",     # 创造学习
    ]
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.config = config or {}
        
        # 学习阶段配置
        self.phase_duration = self.config.get("phase_duration", 1000)
        self.phase_loss_threshold = self.config.get("phase_loss_threshold", 0.1)
        
        # 当前学习阶段
        self.current_phase_idx = 0
        self.current_step_in_phase = 0
        
        # 子学习组件（延迟加载）
        self._sub_components = {}
        self._initialized = False
        
        logger.info("LearningTree 初始化: 阶段数=%d, 每阶段步数=%d",
                    len(self.PHASES), self.phase_duration)
    
    def get_component_name(self) -> str:
        return "learning_tree"
    
    def _init_sub_components(self):
        """初始化子学习组件（延迟加载）
        
        [P413] 子组件列表从配置读取，不硬编码！
        配置格式：
        learning_tree:
          phases:
            perception:
              components:
                - self_supervised
                - curiosity_engine
            prediction:
              components:
                - world_model
            ...
        """
        if self._initialized:
            return
        
        logger.info("LearningTree: 初始化子学习组件...")
        
        # [P413] 从配置读取子组件列表
        phases_config = self.config.get("phases", {})
        
        # [P413] 从配置文件读取组件映射表
        from common.L3_0_base.config.config_router import load_yaml_config
        components_config = load_yaml_config("learning_tree_components")
        component_registry = {k: v for k, v in components_config.items() if not k.startswith("_")}
        
        # 遍历每个学习阶段
        for phase_name in self.PHASES:
            phase_cfg = phases_config.get(phase_name, {})
            components_list = phase_cfg.get("components", [])
            
            # 如果配置里没有，用默认值
            if not components_list:
                components_list = self._get_default_components(phase_name)
            
            # 加载该阶段的子组件
            phase_components = {}
            for comp_name in components_list:
                comp_info = component_registry.get(comp_name)
                if comp_info is None:
                    logger.warning("  ⚠️ 未知组件: %s", comp_name)
                    continue
                
                try:
                    # 动态导入
                    import importlib
                    if comp_info["import_path"].startswith("."):
                        # 相对导入
                        module = importlib.import_module(comp_info["import_path"], package=__package__)
                    else:
                        # 绝对导入
                        module = importlib.import_module(comp_info["import_path"])
                    
                    comp_class = getattr(module, comp_info["class_name"])
                    # [P363] 如果 comp_info 里有 params 段，传给构造函数；否则无参实例化（向后兼容）
                    comp_params = comp_info.get("params", {}) or {}
                    if comp_params:
                        phase_components[comp_name] = comp_class(**comp_params)
                    else:
                        phase_components[comp_name] = comp_class()
                    logger.info("  ✅ %s/%s 加载完成", phase_name, comp_name)
                except Exception as e:
                    logger.warning("  ⚠️ %s/%s 加载失败: %s", phase_name, comp_name, e)
            
            self._sub_components[phase_name] = phase_components
        
        self._initialized = True
        logger.info("LearningTree: 子学习组件初始化完成！")
    
    def _get_default_components(self, phase_name: str) -> list:
        """获取每个阶段的默认组件列表"""
        defaults = {
            "perception": ["self_supervised", "curiosity_engine", "autonomous_learner"],
            "prediction": ["world_model"],
            "decision": ["decision_engine", "hierarchical_rl"],
            "consolidation": ["dream_weight_refiner"],
            "creativity": ["reflection_engine"],
        }
        return defaults.get(phase_name, [])
    
    def get_current_phase(self) -> str:
        """获取当前学习阶段"""
        return self.PHASES[self.current_phase_idx]
    
    def _update_phase(self, loss: float, global_step: int):
        """根据 loss 自动切换学习阶段"""
        self.current_step_in_phase += 1
        
        # 切换条件：
        # 1. loss 低于阈值
        # 2. 当前阶段达到最大步数
        should_switch = (
            loss < self.phase_loss_threshold or
            self.current_step_in_phase >= self.phase_duration
        )
        
        if should_switch:
            old_phase = self.get_current_phase()
            self.current_phase_idx = (self.current_phase_idx + 1) % len(self.PHASES)
            self.current_step_in_phase = 0
            new_phase = self.get_current_phase()
            logger.info(
                "学习阶段切换: %s → %s (loss=%.4f, step=%d)",
                old_phase, new_phase, loss, global_step,
            )
    
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步学习"""
        # 初始化子组件（延迟加载）
        self._init_sub_components()
        
        # 获取当前学习阶段
        phase = self.get_current_phase()
        phase_components = self._sub_components.get(phase, {})
        
        # 执行当前阶段的学习
        # [P0-2] 零损失必须挂在计算图上，禁止 torch.tensor(0.0, requires_grad=True)（叶子节点无 grad_fn）
        zero_loss = next(self.parameters()).sum() * 0.0 if any(p.requires_grad for p in self.parameters()) else torch.zeros(1, requires_grad=True).sum()
        total_loss = zero_loss
        total_metrics = {}
        
        for comp_name, comp in phase_components.items():
            try:
                result = comp.train_step(batch, global_step)
                total_loss = total_loss + result.loss
                total_metrics[f"{phase}/{comp_name}/loss"] = result.metrics.get("loss", 0.0)
            except Exception as e:
                logger.warning("学习阶段 %s 组件 %s 失败: %s", phase, comp_name, e)
        
        # 如果没有子组件，用一个简单的占位 loss（同样挂在计算图上）
        if not phase_components:
            total_loss = zero_loss + 0.01
            total_metrics[f"{phase}/placeholder/loss"] = 0.01
        
        # 更新学习阶段
        self._update_phase(total_loss.item(), global_step)
        
        return TrainStepResult(
            loss=total_loss,
            metrics={
                "learning_tree/current_phase": self.current_phase_idx,
                "learning_tree/current_phase_name": phase,
                "learning_tree/step_in_phase": self.current_step_in_phase,
                **total_metrics,
            },
            auxiliary_losses={},
        )
    
    def get_state(self) -> Dict[str, Any]:
        """获取学习树状态"""
        return {
            "current_phase": self.get_current_phase(),
            "current_phase_idx": self.current_phase_idx,
            "step_in_phase": self.current_step_in_phase,
            "sub_components_loaded": len(self._sub_components),
        }





