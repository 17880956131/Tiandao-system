"""
ModelSystemBridge — 魂魄架构的系统-模型桥接器

职责：
  封装对全脑模型（魂）的所有访问，使系统层（魄）不直接操作模型内部组件。
  
  系统层调用模式：
    bridge.cognize(task_type, inputs, context)  →  全脑认知
    bridge.load_weights(state_dict)             →  权重加载
    bridge.get_model_spec()                     →  模型规格
    bridge.count_parameters()                   →  参数统计
    bridge.think(perception)                   →  直接全脑思考（高级接口）
  
  设计原则：
    - 单一入口：所有系统→模型的调用走 bridge
    - 实例隔离：bridge 持有 BrainSoul 单例，不暴露内部结构
    - 安全降级：桥接器失败时自动降级，不影响系统稳定性
    - 可观测性：每次调用记录到系统事件流
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Union

import torch

logger = logging.getLogger(__name__)


class WholeBrainModelBridge:
    """系统-模型桥接器：系统层通过此桥接器与全脑模型交互"""

    def __init__(self, brain_soul=None):
        self._soul = brain_soul
        self._call_count = 0
        self._last_call_time = 0.0
        self._last_error = None
        self._mode = "rest_default"

    @classmethod
    def from_existing(cls, bridge: "ModelSystemBridge") -> "ModelSystemBridge":
        """从已有 bridge 创建引用（用于系统间共享）"""
        return cls(brain_soul=bridge._soul)

    # ── 核心接口 ──────────────────────────────────────────────

    def cognize(
        self,
        task_type: str,
        inputs: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """统一认知入口：系统层调用此方法触发全脑认知

        Args:
            task_type: 任务类型（如 "language_understanding", "reasoning", "perception"）
            inputs: 输入数据（如 tokens, sensory_ctx 等）
            context: 上下文（如 历史状态, 任务参数 等）

        Returns:
            认知结果字典，包含:
            - logits: 模型输出 logits（如有）
            - state: 全脑认知状态
            - loss: 损失值（如有）
            - metrics: 认知指标
            - mode: 使用的认知模式
        """
        self._call_count += 1
        self._last_call_time = time.time()

        result = {
            "logits": None,
            "state": {},
            "loss": None,
            "metrics": {},
            "mode": self._mode,
            "success": False,
        }

        soul = self._ensure_soul()
        if soul is None:
            self._last_error = "BrainSoul 未就绪"
            result["error"] = self._last_error
            return result

        # 切换模式
        mode_map = {
            "language_understanding": "language_understanding",
            "reasoning": "reasoning",
            "perception": "perception_sensory",
            "learning": "learning_training",
            "rest": "rest_default",
        }
        target_mode = mode_map.get(task_type, "language_understanding")
        if target_mode != self._mode:
            assembler = soul.assembler
            if assembler is not None:
                assembler.switch_mode(target_mode)
            self._mode = target_mode

        # 构造感知输入
        perception = self._build_perception(task_type, inputs, context)

        # 执行全脑思考
        try:
            think_result = soul.think(perception)
            if think_result:
                result["state"] = think_result.get("state", {})
                result["mode"] = think_result.get("mode", self._mode)
                result["success"] = True

                # 尝试提取 logits
                state = result["state"]
                if "logits" in state:
                    raw = state["logits"]
                    result["logits"] = self._extract_tensor(raw)
                elif "language_output" in state:
                    lo = state["language_output"]
                    if isinstance(lo, tuple):
                        result["logits"] = self._extract_tensor(lo[0])
                    else:
                        result["logits"] = self._extract_tensor(lo)

                # 提取指标
                result["metrics"] = self._extract_metrics(state)

        except Exception as e:
            self._last_error = str(e)
            logger.error("[ModelSystemBridge] cognize 失败: %s", e)
            result["error"] = str(e)

        # [P465-Codex] 审查闸门信号：魄侧据此触发天规/天劫审查（配置驱动，L8 降级）
        self._attach_review_gate(result)

        return result

    def _attach_review_gate(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """[P465-Codex] 审查闸门信号：读 agent_orchestration 配置，暴露魄侧审查触发信号。

        Codex AGENT SYSTEM 架构对照：architect 只审查不写码、done 前 review。
        天道魄侧天规(check_compliance)/天劫(scan_and_clean)/天牢(RecidivismDetector)
        承担执行后审查。本方法在 cognize 输出上附 review_gate 字段，魄侧调用方
        （系统编排）据此触发 pre_execution(天规) / post_execution(天劫·天牢) 审查，
        形成"计划→执行→审查"编排闭环信号。

        L8：配置不可用/异常 → enabled=False 降级，不 crash。
        """
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            cfg = load_yaml_config("agent_orchestration", required=False) or {}
            gate = (cfg.get("agent_orchestration") or {}).get("review_gate", {})
            result["review_gate"] = {
                "enabled": bool(gate.get("enabled", True)),
                "stage": "post_execution",
                "reviewers": gate.get("reviewer_agents", ["tiangui", "tianjie"]),
                "pre_execution": gate.get("review_stages", {}).get("pre_execution", ["tiangui"]),
                "post_execution": gate.get("review_stages", {}).get("post_execution", ["tianjie", "tianlao"]),
                "status": "pending",  # 魄侧触发审查后更新为 running/done
            }
        except Exception:  # noqa: BLE001 — L8 降级
            result["review_gate"] = {
                "enabled": False, "stage": "post_execution",
                "status": "error", "error": "config_unavailable",
            }
        return result

    def think(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """直接全脑思考（高级接口，用于训练和深度推理）"""
        self._call_count += 1
        self._last_call_time = time.time()

        soul = self._ensure_soul()
        if soul is None:
            return {"state": {}, "error": "BrainSoul 未就绪"}

        try:
            return soul.think(perception) or {"state": {}}
        except Exception as e:
            self._last_error = str(e)
            logger.error("[ModelSystemBridge] think 失败: %s", e)
            return {"state": {}, "error": str(e)}

    # ── 权重管理 ──────────────────────────────────────────────

    def load_weights(self, state_dict: Dict[str, Any], strict: bool = False) -> int:
        """通过桥接器加载模型权重"""
        soul = self._ensure_soul()
        if soul is None:
            logger.warning("[ModelSystemBridge] load_weights: BrainSoul 未就绪")
            return 0

        assembler = soul.assembler
        if assembler is None:
            return 0

        loaded = 0
        for comp_name, sd in state_dict.items():
            comp = assembler.get_component(comp_name)
            if comp is not None and isinstance(comp, torch.nn.Module):
                try:
                    comp.load_state_dict(sd, strict=strict)
                    loaded += 1
                except Exception as e:
                    logger.debug("[ModelSystemBridge] 权重加载跳过 %s: %s", comp_name, e)

        return loaded

    def save_weights(self) -> Dict[str, Any]:
        """保存全脑模型权重"""
        soul = self._ensure_soul()
        if soul is None:
            return {}

        assembler = soul.assembler
        if assembler is None:
            return {}

        state_dict = {}
        for region_name, region_data in assembler._regions.items():
            instances = getattr(region_data, 'components', {})
            if not instances:
                instances = getattr(region_data, 'instances', {})
            if isinstance(region_data, dict):
                instances = region_data.get("instances", {})
            for comp_name, comp in instances.items():
                if isinstance(comp, torch.nn.Module):
                    state_dict[f"{region_name}/{comp_name}"] = comp.state_dict()

        return state_dict

    # ── 模型信息 ──────────────────────────────────────────────

    def get_model_spec(self) -> Dict[str, Any]:
        """获取模型架构规格（只读）"""
        soul = self._ensure_soul()
        if soul is None:
            return {}

        assembler = soul.assembler
        if assembler is None:
            return {}

        spec = {
            "active_regions": len([r for r, d in assembler._regions.items()
                                   if hasattr(d, 'is_active') and d.is_active()]),
            "total_regions": len(assembler._regions),
            "mode": assembler.current_mode() if hasattr(assembler, 'current_mode') else self._mode,
            "brain_soul_awake": soul.is_awake,
        }

        # 获取语言模型规格
        lm = assembler.get_component("self_assembling_model")
        if lm is not None:
            if hasattr(lm, 'architecture_spec'):
                spec["language_model"] = lm.architecture_spec
            elif hasattr(lm, 'config') and isinstance(lm.config, dict):
                spec["language_model"] = lm.config

        return spec

    def count_parameters(self, trainable_only: bool = False) -> Dict[str, int]:
        """统计全脑模型参数"""
        soul = self._ensure_soul()
        if soul is None:
            return {"total": 0, "trainable": 0}

        assembler = soul.assembler
        if assembler is None:
            return {"total": 0, "trainable": 0}

        total = 0
        trainable = 0
        by_region: Dict[str, int] = {}

        for region_name, region_data in assembler._regions.items():
            instances = getattr(region_data, 'components', {})
            if not instances:
                instances = getattr(region_data, 'instances', {})
            if isinstance(region_data, dict):
                instances = region_data.get("instances", {})

            region_total = 0
            for comp_name, comp in instances.items():
                if isinstance(comp, torch.nn.Module):
                    for p in comp.parameters():
                        total += p.numel()
                        region_total += p.numel()
                        if p.requires_grad:
                            trainable += p.numel()

            if region_total > 0:
                by_region[region_name] = region_total

        return {
            "total": total,
            "trainable": trainable,
            "by_region": by_region,
        }

    # ── 运行时状态 ──────────────────────────────────────────────

    @property
    def is_awake(self) -> bool:
        """全脑模型是否已觉醒"""
        return self._soul is not None and self._soul.is_awake

    @property
    def soul(self):
        """获取 BrainSoul 实例（仅供内部框架使用）"""
        return self._soul

    @property
    def assembler(self):
        """获取 DynamicBrainAssembler 实例（仅供内部框架使用）"""
        return self._soul.assembler if self._soul else None

    @property
    def call_stats(self) -> Dict[str, Any]:
        """获取调用统计"""
        return {
            "call_count": self._call_count,
            "last_call_time": self._last_call_time,
            "mode": self._mode,
            "last_error": self._last_error,
        }

    # ── 私有方法 ──────────────────────────────────────────────

    def _ensure_soul(self):
        """确保 BrainSoul 可用"""
        if self._soul is None:
            try:
                from whole_brain.interfaces.brain_soul import BrainSoul
                self._soul = BrainSoul()
            except Exception:
                return None
        return self._soul

    def _build_perception(
        self,
        task_type: str,
        inputs: Optional[Dict[str, Any]],
        context: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """根据任务类型构造感知输入"""
        perception = {}

        if inputs:
            perception.update(inputs)

        if context:
            perception["context"] = context

        # 确保必要字段存在
        if "task_type" not in perception:
            perception["task_type"] = task_type

        return perception

    def _extract_tensor(self, obj: Any) -> Optional[torch.Tensor]:
        """从各种类型中提取 torch.Tensor"""
        if obj is None:
            return None
        if isinstance(obj, torch.Tensor):
            return obj
        if hasattr(obj, 'logits') and isinstance(obj.logits, torch.Tensor):
            return obj.logits
        if hasattr(obj, 'tensor') and isinstance(obj.tensor, torch.Tensor):
            return obj.tensor
        if hasattr(obj, 'output') and isinstance(obj.output, torch.Tensor):
            return obj.output
        # 尝试 .data 属性
        if hasattr(obj, 'data') and isinstance(obj.data, torch.Tensor):
            return obj.data
        return None

    def _extract_metrics(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """从全脑状态中提取认知指标"""
        metrics = {}

        # 意识指标
        for key in ("coherence", "entropy", "purity", "stability",
                     "hilbert_energy", "consciousness_level"):
            if key in state:
                val = state[key]
                if isinstance(val, (int, float)):
                    metrics[key] = val
                elif isinstance(val, torch.Tensor) and val.numel() == 1:
                    metrics[key] = val.item()

        # 推理指标
        for key in ("graph_result", "reasoning_result", "decision"):
            if key in state:
                val = state[key]
                if isinstance(val, torch.Tensor):
                    metrics[f"{key}_norm"] = val.norm().item()
                    metrics[f"{key}_shape"] = tuple(val.shape)

        # 时间戳
        metrics["timestamp"] = time.time()

        return metrics
