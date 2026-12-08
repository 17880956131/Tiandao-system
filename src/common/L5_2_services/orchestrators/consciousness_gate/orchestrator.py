# -*- coding: utf-8 -*-
"""ConsciousnessGateOrchestrator — 意识门控编排服务 (L5 服务层)

金字塔定位:
  L4_1_models/cognitive/consciousness_gateway/gate.py ← ConsciousnessGate 纯算法
  │
  └── L5_2_services/orchestrators/consciousness_gate/orchestrator.py ← 本文件
        ConsciousnessGateOrchestrator  编排层

职责 (编排/调度 — L5):
  - 绑定认知矩阵实例
  - 绑定三线验证器
  - 绑定神经网络验证线
  - gate_and_submit(): 调用 L4 门控 → 条件性矩阵提交
  - 状态聚合
  - 配置驱动构建

L4 模型层 与 L5 服务层 的分工:
  L4 ConsciousnessGate:    纯算法 (评分、阈值、决策, 无副作用)
  L5 Orchestrator:          编排   (绑定、提交、状态、配置)

用法:
  orch = ConsciousnessGateOrchestrator()
  orch.bind_matrix(cognitive_matrix)
  orch.bind_gate(gate_instance)

  decision = orch.gate_and_submit(
      frequency_data={"energy": 0.8, ...},
      knowledge_data={...},
      neural_data=hidden_state,
  )
  # → 调用 L4 gate.evaluate() → 若通过 → matrix.update()
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("ConsciousnessGateOrchestrator")


class ConsciousnessGateOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ConsciousnessGateOrchestrator是意识门控编排服务(L5)，封装矩阵绑定与提交+验证器绑定+配置驱动初始化+线程安全状态管理。)

    意识门控编排服务 — L5 服务层

    封装:
      - 矩阵绑定与提交
      - 验证器绑定
      - 配置驱动初始化
      - 线程安全的状态管理
    """

    def __init__(self, name: str = "ConsciousnessGateOrchestrator"):
        super().__init__(name=name)

        # ── 绑定的模块 (由外部注入) ──
        # 自动创建默认 L4 门控 (可后续通过 bind_gate 覆盖)
        from common.L4_1_models.cognitive.consciousness_gateway.gate import (
            ConsciousnessGate,
        )
        self._gate = ConsciousnessGate()
        self._matrix = None          # CognitiveMatrixCore
        self._triple_verify = None   # TripleLineVerification
        self._neural_verifier = None # NeuralVerificationLine

        # ── 状态 ──
        self._lock = threading.RLock()
        self._enabled: bool = True
        self._last_decision = None

        logger.info("意识门控编排器初始化: 等待绑定")

    # ── 绑定方法 ──

    def bind_gate(self, gate):
        """绑定 L4 门控算法"""
        self._gate = gate
        logger.info("L4门控已绑定: %s", type(gate).__name__)

    def bind_matrix(self, cognitive_matrix):
        """绑定认知矩阵核心"""
        self._matrix = cognitive_matrix
        logger.info("认知矩阵已绑定")

    def bind_verifier(self, triple_verify=None, neural_verify=None):
        """绑定验证器"""
        if triple_verify is not None:
            self._triple_verify = triple_verify
            logger.info("三线验证器已绑定")
        if neural_verify is not None:
            self._neural_verifier = neural_verify
            logger.info("神经网络验证线已绑定")

    # ── 配置初始化 ──

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        gate=None,
    ) -> "ConsciousnessGateOrchestrator":
        """从配置字典创建编排器

        配置来源优先级:
          1. cognitive_matrix_assembly.yaml (组件 default_config, 单一权威来源)
          2. unified_training.yaml performance.consciousness_gate (运行时覆盖)

        用法:
          orch = ConsciousnessGateOrchestrator.from_config(training_config)
        """
        import os
        orch = cls()

        cfg = config.get("consciousness_gate", {})
        orch._enabled = cfg.get("enabled", True)

        # ── 读取 assembly 默认配置（单一权威来源）──
        assembly_defaults: Dict[str, Any] = {}
        try:
            import yaml
            assembly_path = os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "..",
                "configs", "cognitive_matrix_assembly.yaml",
            )
            # 规范化路径
            assembly_path = os.path.normpath(assembly_path)
            # P327 路由优先：优先经配置路由解析装配配置，失败回退 L8 旧路径
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("cognitive_matrix_assembly", required=False)
                if _routed and os.path.exists(_routed):
                    assembly_path = _routed
            except Exception as e:
                logger.debug("from_config 操作失败: %s", e)
            if os.path.exists(assembly_path):
                with open(assembly_path, "r", encoding="utf-8") as f:
                    assembly = yaml.safe_load(f)
                # 查找 consciousness_gate 组件的 default_config
                for comp in (
                    assembly.get("attention_gating", {}).get("components", [])
                ):
                    if comp.get("name") == "consciousness_gate":
                        assembly_defaults = comp.get("default_config", {})
                        break
        except Exception as e:
            logger.debug("from_config 操作失败: %s", e)  # assembly 不可用时使用类默认值

        # ── 创建门控: assembly 默认 + 训练配置覆盖 ──
        if gate is None:
            from common.L4_1_models.cognitive.consciousness_gateway.gate import (
                ConsciousnessGate,
            )
            gate_kwargs = {
                "base_threshold": assembly_defaults.get("base_threshold", 0.50),
                "min_threshold": assembly_defaults.get("min_threshold", 0.30),
                "max_threshold": assembly_defaults.get("max_threshold", 0.85),
            }
            # 训练配置中的显式覆盖（如果提供）
            for key in ("base_threshold", "min_threshold", "max_threshold"):
                if key in cfg:
                    gate_kwargs[key] = cfg[key]

            gate = ConsciousnessGate(**gate_kwargs)

            # 权重: assembly 默认 → 训练覆盖
            weights = (
                cfg.get("line_weights")
                or assembly_defaults.get("line_weights")
            )
            if weights:
                gate.update_line_weights(weights)

        orch.bind_gate(gate)

        # 神经网络验证线
        nn_cfg = cfg.get("neural_verification_line", {})
        if nn_cfg.get("enabled", False):
            try:
                from common.L4_1_models.cognitive.consciousness_gateway.neural_verification_line import (
                    NeuralVerificationLine,
                )
                nv = NeuralVerificationLine(
                    dim=nn_cfg.get("dim", 128),
                )
                orch.bind_verifier(neural_verify=nv)
            except Exception as e:
                logger.warning("神经网络验证线初始化失败: %s", e)

        logger.info("编排器从配置初始化完成: enabled=%s, threshold=%.2f",
                     orch._enabled, gate.base_threshold)
        return orch

    # ── 核心编排 ──

    def gate_and_submit(
        self,
        frequency_data: Dict[str, float],
        knowledge_data: Dict[str, Any],
        neural_data: Any,
        visual_feat: Optional[np.ndarray] = None,
        text_feat: Optional[np.ndarray] = None,
        scenario: str = "DEFAULT",
    ):
        """核心编排: L4门控 → 条件性矩阵提交

        1. 调用 L4 ConsciousnessGate.evaluate() (纯算法)
        2. 若通过 AND 矩阵已绑定 → 调用 matrix.update()
        3. 自动调整阈值
        4. 返回决策
        """
        if not self._enabled or self._gate is None:
            return None

        with self._lock:
            # ── 1) L4 纯算法门控 ──
            nn_score = None
            if self._neural_verifier is not None and visual_feat is not None:
                try:
                    nn_score = self._neural_verifier.evaluate(visual_feat)
                except Exception as e:
                    logger.debug("gate_and_submit 操作失败: %s", e)

            decision = self._gate.evaluate(
                frequency_data=frequency_data,
                knowledge_data=knowledge_data,
                neural_data=neural_data,
                neural_net_score=nn_score,
                scenario=scenario,
            )

            # ── 2) 条件性矩阵提交 ──
            if decision.passed and self._matrix is not None:
                self._submit_to_matrix(
                    frequency_data, knowledge_data, neural_data,
                    visual_feat=visual_feat, text_feat=text_feat,
                    consensus=decision.consensus_score,
                )

            # ── 3) 自动调整 ──
            self._gate.auto_adjust_threshold()

            self._last_decision = decision
            return decision

    def _submit_to_matrix(
        self,
        frequency_data: Dict[str, float],
        knowledge_data: Dict[str, Any],
        neural_data: Any,
        visual_feat: Optional[np.ndarray] = None,
        text_feat: Optional[np.ndarray] = None,
        consensus: float = 0.5,
    ):
        """提交通过门控的信息到认知矩阵"""
        if self._matrix is None or self._gate is None:
            return

        try:
            entity_dim = getattr(self._matrix, 'entity_dim', 64)
            relation_dim = getattr(self._matrix, 'relation_dim', 32)
            state_dim = getattr(self._matrix, 'state_dim', 128)

            v_feat = self._gate.encode_to_vector(
                frequency_data if visual_feat is None else visual_feat,
                entity_dim,
            )
            g_feat = self._gate.encode_to_vector(knowledge_data, relation_dim)
            n_feat = self._gate.encode_to_vector(neural_data, state_dim)

            v_feat *= consensus
            g_feat *= consensus
            n_feat *= consensus

            self._matrix.update(
                visual_feat=v_feat,
                graph_feat=g_feat,
                imagined_feat=n_feat,
                text_feat=text_feat,
            )

            logger.debug("矩阵已更新: dims=(%d,%d,%d) consensus=%.3f",
                         len(v_feat), len(g_feat), len(n_feat), consensus)

        except Exception as e:
            logger.warning("矩阵提交失败: %s", e, exc_info=True)

    # ── 状态 ──

    def get_state(self) -> Dict[str, Any]:
        """获取编排器状态"""
        state = {
            "enabled": self._enabled,
            "last_decision_passed": (
                self._last_decision.passed
                if self._last_decision else None
            ),
        }
        if self._gate is not None:
            state["gate"] = self._gate.get_stats()
        return state

    @property
    def gate(self):
        return self._gate

    @property
    def last_decision(self):
        return self._last_decision
