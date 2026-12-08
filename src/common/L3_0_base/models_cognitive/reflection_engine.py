# -*- coding: utf-8 -*-
"""
reflection_engine.py
反思引擎 - 从错误中溯源与学习的元认知机制

核心流程：
执行 → 错误检测 → 回溯溯源 → 根因分析 → 反思生成 → 经验存储 → 策略调整

与深度思考算法的关系：
- 深度思考：事前/事中主动推理
- 反思算法：事后错误溯源与修正
- 二者结合形成完整的元认知闭环
"""

import time
import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from common.L1_0_definitions.constants.path_constants import REFLECTIONS_DIR

from common.L3_0_base import BaseModule


class ErrorType(Enum):
    """错误类型枚举"""
    DATA_MISMATCH = "data_mismatch"           # 数据不匹配
    ALGORITHM_DEFECT = "algorithm_defect"    # 算法缺陷
    PARAMETER_INVALID = "parameter_invalid"    # 参数不当
    ENVIRONMENT_INTERFERENCE = "env_interference"  # 环境干扰
    LOGIC_ERROR = "logic_error"              # 逻辑错误
    CONFIGURATION = "configuration"          # 配置错误
    UNKNOWN = "unknown"                      # 未知错误


class RootCauseType(Enum):
    """根因类型枚举"""
    INPUT_DATA = "input_data"                # 输入数据问题
    PROCESS_LOGIC = "process_logic"           # 处理逻辑问题
    RESOURCE_CONSTRAINT = "resource"        # 资源约束
    EXTERNAL_DEPENDENCY = "external"         # 外部依赖问题
    CONFIGURATION = "configuration"          # 配置问题
    TIMING_SYNCHRONIZATION = "timing"       # 时序同步问题
    UNKNOWN = "unknown"                      # 未知根因


@dataclass
class ExecutionStep:
    """执行步骤记录"""
    step_id: str
    operation: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    timestamp: float
    duration_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalityLink:
    """因果关系链接"""
    from_step: str
    to_step: str
    link_type: str  # data_flow, control_flow, resource
    data_keys: List[str] = field(default_factory=list)


from common.L3_0_base.base.health.tracker import ErrorRecord


@dataclass
class BacktrackResult:
    """回溯结果"""
    error_step_id: str
    affected_steps: List[str]
    critical_path: List[str]
    suspicion_scores: Dict[str, float]


@dataclass
class RootCauseAnalysis:
    """根因分析结果"""
    hypothesis: str
    confidence: float
    cause_type: RootCauseType
    evidence: List[str]
    affected_components: List[str]


@dataclass
class Reflection:
    """反思记录"""
    reflection_id: str
    error_record: ErrorRecord
    backtrack_result: BacktrackResult
    root_cause: RootCauseAnalysis
    suggestion: str
    timestamp: float
    resolved: bool = False
    resolution_notes: str = ""


class CausalityGraph:
    """
    因果图 - 记录执行过程中的因果关系
    支持正向数据流追踪和反向溯源
    """

    def __init__(self):
        self.nodes: Dict[str, ExecutionStep] = {}
        self.edges: List[CausalityLink] = []
        self.step_dependencies: Dict[str, List[str]] = {}  # step -> depends_on
        self.step_affects: Dict[str, List[str]] = {}      # step -> affects
        self.step_counter = 0

    def add_step(self, operation: str, inputs: Dict, outputs: Dict,
                 duration_ms: float, metadata: Dict = None) -> str:
        """添加执行步骤到因果图"""
        self.step_counter += 1
        step_id = f"step_{self.step_counter:04d}"

        step = ExecutionStep(
            step_id=step_id,
            operation=operation,
            inputs=inputs,
            outputs=outputs,
            timestamp=time.time(),
            duration_ms=duration_ms,
            metadata=metadata or {}
        )

        self.nodes[step_id] = step
        self.step_dependencies[step_id] = []
        self.step_affects[step_id] = []

        return step_id

    def link_steps(self, from_step: str, to_step: str,
                   link_type: str = "data_flow",
                   data_keys: List[str] = None):
        """连接两个步骤的因果关系"""
        if from_step not in self.nodes or to_step not in self.nodes:
            return

        link = CausalityLink(
            from_step=from_step,
            to_step=to_step,
            link_type=link_type,
            data_keys=data_keys or []
        )
        self.edges.append(link)

        if to_step not in self.step_dependencies:
            self.step_dependencies[to_step] = []
        self.step_dependencies[to_step].append(from_step)

        if from_step not in self.step_affects:
            self.step_affects[from_step] = []
        self.step_affects[from_step].append(to_step)

    def get_dependencies(self, step_id: str) -> List[str]:
        """获取步骤的所有依赖"""
        return self.step_dependencies.get(step_id, [])

    def get_affected(self, step_id: str) -> List[str]:
        """获取受步骤影响的所有步骤"""
        return self.step_affects.get(step_id, [])

    def clear_old_steps(self, keep_recent: int = 100):
        """清理旧的步骤，保留最近的"""
        if len(self.nodes) <= keep_recent:
            return

        sorted_steps = sorted(self.nodes.keys(),
                             key=lambda x: self.nodes[x].timestamp)
        steps_to_remove = sorted_steps[:-keep_recent]

        for step_id in steps_to_remove:
            del self.nodes[step_id]
            if step_id in self.step_dependencies:
                del self.step_dependencies[step_id]
            if step_id in self.step_affects:
                del self.step_affects[step_id]

        self.edges = [e for e in self.edges
                     if e.from_step in self.nodes and e.to_step in self.nodes]


class L3ReflectionEngine(BaseModule):
    """
    (P37 审计：项目共约100个Engine类。ReflectionEngine(L3)是反思引擎元认知核心组件，7个核心功能。与L4_1_models/transformer/reflection中的ReflectionEngine同名但功能不同，此为L3基础层实现。)

    反思引擎 - 元认知核心组件

    核心功能：
    1. 执行轨迹记录
    2. 因果图构建
    3. 错误检测
    4. 回溯溯源
    5. 根因分析
    6. 反思经验存储
    7. 策略调整建议
    """

    def __init__(self, memory_capacity: int = 1000):
        super().__init__(name='ReflectionEngine')
        self.causality_graph = CausalityGraph()
        self.execution_history: deque = deque(maxlen=100)
        self.reflection_memory: List[Reflection] = []
        self.memory_capacity = memory_capacity

        self.step_counter = 0
        self.error_counter = 0
        self.reflection_counter = 0

        self.root_cause_rules = self._init_root_cause_rules()
        self.error_patterns = self._init_error_patterns()

        from .reflection_signature import ReflectionSignature, CrossLayerSignatureComparator
        self._signature_class = ReflectionSignature
        self._comparator = CrossLayerSignatureComparator()
        self._signature_history: List[ReflectionSignature] = []

    def _init_root_cause_rules(self) -> Dict[RootCauseType, List[str]]:
        """初始化根因推断规则"""
        return {
            RootCauseType.INPUT_DATA: [
                "数据格式不匹配",
                "数据类型错误",
                "数据范围越界",
                "数据缺失"
            ],
            RootCauseType.PROCESS_LOGIC: [
                "算法逻辑错误",
                "条件判断失误",
                "循环处理异常",
                "递归深度超限"
            ],
            RootCauseType.RESOURCE_CONSTRAINT: [
                "内存不足",
                "计算超时",
                "并发冲突",
                "资源耗尽"
            ],
            RootCauseType.EXTERNAL_DEPENDENCY: [
                "外部服务不可用",
                "依赖模块缺失",
                "API调用失败",
                "网络连接断开"
            ],
            RootCauseType.CONFIGURATION: [
                "参数配置错误",
                "环境变量缺失",
                "路径配置错误",
                "权限配置不当"
            ],
            RootCauseType.TIMING_SYNCHRONIZATION: [
                "时序竞争",
                "死锁",
                "超时未响应",
                "状态不一致"
            ]
        }

    def _init_error_patterns(self) -> Dict[str, Tuple[ErrorType, float]]:
        """初始化错误模式匹配"""
        return {
            "mismatch": (ErrorType.DATA_MISMATCH, 0.9),
            "invalid": (ErrorType.PARAMETER_INVALID, 0.85),
            "timeout": (ErrorType.ENVIRONMENT_INTERFERENCE, 0.7),
            "null": (ErrorType.DATA_MISMATCH, 0.8),
            "overflow": (ErrorType.PARAMETER_INVALID, 0.75),
            "undefined": (ErrorType.ALGORITHM_DEFECT, 0.6),
            "permission": (ErrorType.CONFIGURATION, 0.8)
        }

    def record_execution(self, operation: str, inputs: Dict,
                         outputs: Dict, duration_ms: float,
                         metadata: Dict = None) -> str:
        """记录执行步骤"""
        step_id = self.causality_graph.add_step(
            operation, inputs, outputs, duration_ms, metadata
        )

        self.execution_history.append({
            'step_id': step_id,
            'operation': operation,
            'timestamp': time.time()
        })

        return step_id

    def link_execution(self, from_step: str, to_step: str,
                       link_type: str = "data_flow",
                       data_keys: List[str] = None):
        """链接两个执行步骤"""
        self.causality_graph.link_steps(
            from_step, to_step, link_type, data_keys
        )

    def detect_error(self, expected: Any, actual: Any,
                    tolerance: float = 1e-6) -> bool:
        """检测错误"""
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return abs(expected - actual) > tolerance
        elif isinstance(expected, (str, list, dict)):
            return expected != actual
        else:
            return expected != actual

    def classify_error(self, error_message: str,
                      context: Dict) -> ErrorType:
        """分类错误类型"""
        error_lower = error_message.lower()

        for pattern, (error_type, _) in self.error_patterns.items():
            if pattern in error_lower:
                return error_type

        if "type" in context and "format" in str(context):
            return ErrorType.DATA_MISMATCH
        elif "algorithm" in error_lower or "logic" in error_lower:
            return ErrorType.ALGORITHM_DEFECT
        elif "parameter" in error_lower or "config" in error_lower:
            return ErrorType.PARAMETER_INVALID
        elif "timeout" in error_lower or "memory" in error_lower:
            return ErrorType.ENVIRONMENT_INTERFERENCE
        else:
            return ErrorType.UNKNOWN

    def backtrack(self, error_step_id: str) -> BacktrackResult:
        """回溯溯源 - 从错误点反向遍历依赖链"""
        visited = set()
        affected_steps = []
        critical_path = []

        def dfs_backtrack(step_id: str, depth: int = 0):
            if step_id in visited:
                return
            visited.add(step_id)

            dependencies = self.causality_graph.get_dependencies(step_id)

            if dependencies:
                for dep_id in dependencies:
                    dfs_backtrack(dep_id, depth + 1)
                    critical_path.append(dep_id)
            else:
                critical_path.append(step_id)

            affected_steps.append(step_id)

        dfs_backtrack(error_step_id)

        suspicion_scores = self._compute_suspicion_scores(
            affected_steps, error_step_id
        )

        return BacktrackResult(
            error_step_id=error_step_id,
            affected_steps=affected_steps,
            critical_path=list(reversed(critical_path)),
            suspicion_scores=suspicion_scores
        )

    def _compute_suspicion_scores(self, affected_steps: List[str],
                                   error_step_id: str) -> Dict[str, float]:
        """计算每步的嫌疑分数"""
        scores = {}

        for step_id in affected_steps:
            step = self.causality_graph.nodes.get(step_id)
            if not step:
                continue

            score = 0.5

            if step.inputs:
                score += 0.1
            if len(self.causality_graph.get_affected(step_id)) > 0:
                score += 0.15

            if step_id == error_step_id:
                score = 1.0
            elif len(self.causality_graph.get_affected(error_step_id)) > 0:
                if error_step_id in self.causality_graph.get_affected(step_id):
                    score += 0.2

            scores[step_id] = min(1.0, score)

        return scores

    def analyze_root_cause(self, backtrack_result: BacktrackResult,
                          error_record: ErrorRecord) -> RootCauseAnalysis:
        """根因分析"""
        most_suspicious_id = max(
            backtrack_result.suspicion_scores.items(),
            key=lambda x: x[1]
        )[0] if backtrack_result.suspicion_scores else None

        cause_type = RootCauseType.UNKNOWN
        hypothesis = "无法确定根因"
        confidence = 0.3
        evidence = []
        affected_components = []

        if most_suspicious_id:
            suspicious_step = self.causality_graph.nodes.get(most_suspicious_id)
            if suspicious_step:
                affected_components = [suspicious_step.operation]

                error_msg = str(error_record.actual)
                for cause_type_key, patterns in self.root_cause_rules.items():
                    for pattern in patterns:
                        if pattern in error_msg:
                            cause_type = cause_type_key
                            hypothesis = f"可能由于{pattern}导致"
                            confidence = 0.7
                            evidence.append(f"错误信息包含: {pattern}")
                            break

                if suspicious_step.inputs:
                    evidence.append(f"输入数据: {list(suspicious_step.inputs.keys())}")
                if suspicious_step.duration_ms > 1000:
                    evidence.append(f"执行耗时: {suspicious_step.duration_ms:.2f}ms")

        return RootCauseAnalysis(
            hypothesis=hypothesis,
            confidence=confidence,
            cause_type=cause_type,
            evidence=evidence,
            affected_components=affected_components
        )

    def generate_suggestion(self, root_cause: RootCauseAnalysis,
                           error_record: ErrorRecord) -> str:
        """生成修正建议"""
        suggestions = {
            RootCauseType.INPUT_DATA: "请检查输入数据格式、类型和范围，确保数据预处理正确",
            RootCauseType.PROCESS_LOGIC: "请审查算法逻辑，检查条件判断和循环处理是否正确",
            RootCauseType.RESOURCE_CONSTRAINT: "请优化资源使用，增加内存或调整超时设置",
            RootCauseType.EXTERNAL_DEPENDENCY: "请检查外部服务可用性，确保依赖模块正确加载",
            RootCauseType.CONFIGURATION: "请检查配置参数，确保环境变量和路径设置正确",
            RootCauseType.TIMING_SYNCHRONIZATION: "请优化时序控制，添加适当的同步机制",
            RootCauseType.UNKNOWN: "建议进行更详细的错误日志分析，确定具体根因"
        }

        base_suggestion = suggestions.get(
            root_cause.cause_type,
            suggestions[RootCauseType.UNKNOWN]
        )

        if root_cause.evidence:
            evidence_summary = "; ".join(root_cause.evidence[:3])
            return f"{base_suggestion}。证据: {evidence_summary}"
        return base_suggestion

    def analyze_error(self, current_output: Any = None,
                      expected_output: Any = None,
                      **kwargs) -> Optional[Reflection]:
        """
        分析错误 — 配置驱动入口
        
        映射到 reflect 方法，参数名适配配置文件中的命名
        
        Args:
            current_output: 实际输出 (映射为 actual)
            expected_output: 期望输出 (映射为 expected)
            **kwargs: 其他参数 (error_step_id 等)
        """
        error_step_id = kwargs.get('error_step_id', f"auto_{self.error_counter:04d}")
        context = kwargs.get('context', {})
        
        return self.reflect(
            expected=expected_output,
            actual=current_output,
            error_step_id=error_step_id,
            context=context
        )

    def reflect(self, expected: Any, actual: Any,
               error_step_id: str, context: Dict = None) -> Optional[Reflection]:
        """主入口 - 执行完整反思流程"""
        if not self.detect_error(expected, actual):
            return None

        self.error_counter += 1
        error_id = f"error_{self.error_counter:04d}"

        error_record = ErrorRecord(
            error_id=error_id,
            error_type=self.classify_error(
                str(actual), context or {}
            ),
            expected=expected,
            actual=actual,
            error_step_id=error_step_id,
            timestamp=time.time(),
            context=context or {}
        )

        backtrack_result = self.backtrack(error_step_id)

        root_cause = self.analyze_root_cause(backtrack_result, error_record)

        suggestion = self.generate_suggestion(root_cause, error_record)

        self.reflection_counter += 1
        reflection_id = f"reflection_{self.reflection_counter:04d}"

        reflection = Reflection(
            reflection_id=reflection_id,
            error_record=error_record,
            backtrack_result=backtrack_result,
            root_cause=root_cause,
            suggestion=suggestion,
            timestamp=time.time()
        )

        self.reflection_memory.append(reflection)

        if len(self.reflection_memory) > self.memory_capacity:
            self.reflection_memory = self.reflection_memory[-self.memory_capacity:]

        signature = self.sign_reflection(reflection)
        return reflection

    def sign_reflection(self, reflection: 'Reflection') -> 'ReflectionSignature':
        """
        为反思结果生成统一状态签名

        借鉴塔珀公式"公式画出自身"特性：
        - 塔珀公式：公式画出自身
        - 本实现：L3 反思结果能被 L4 反思"看到"

        Args:
            reflection: 反思结果对象

        Returns:
            ReflectionSignature: 统一反思层状态签名
        """
        state_dict = {
            'error_type': reflection.error_record.error_type.value,
            'root_cause': reflection.root_cause.cause_type.value,
            'confidence': reflection.root_cause.confidence,
            'suggestion': reflection.suggestion[:100],
            'timestamp': reflection.timestamp,
            'error_step_id': reflection.error_record.error_step_id
        }

        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter(algorithm="xxhash")
        fingerprint, _ = fp.compute(state_dict)

        signature = self._signature_class(
            fingerprint=fingerprint,
            layer="L3",
            error_type=reflection.error_record.error_type.value,
            root_cause=reflection.root_cause.cause_type.value,
            timestamp=reflection.timestamp,
            severity=1.0 - reflection.root_cause.confidence,
            metadata={
                'reflection_id': reflection.reflection_id,
                'error_id': reflection.error_record.error_id
            }
        )

        self._signature_history.append(signature)
        if len(self._signature_history) > 100:
            self._signature_history = self._signature_history[-100:]

        return signature

    def get_signature_history(self) -> List['ReflectionSignature']:
        """获取反思签名历史"""
        return self._signature_history

    def compare_with_l4_signature(self, l4_signature: 'ReflectionSignature') -> Dict[str, Any]:
        """
        与 L4 反思签名比对

        Args:
            l4_signature: L4 反思引擎生成的签名

        Returns:
            比对结果
        """
        latest_l3 = self._signature_history[-1] if self._signature_history else None
        if not latest_l3:
            return {'error': 'No L3 signature history available'}

        return self._comparator.compare(latest_l3, l4_signature)

    def get_reflection_summary(self) -> Dict:
        """获取反思摘要"""
        if not self.reflection_memory:
            return {"total_reflections": 0, "message": "暂无反思记录"}

        error_types = {}
        cause_types = {}
        for r in self.reflection_memory:
            et = r.error_record.error_type.value
            ct = r.root_cause.cause_type.value
            error_types[et] = error_types.get(et, 0) + 1
            cause_types[ct] = cause_types.get(ct, 0) + 1

        return {
            "total_reflections": len(self.reflection_memory),
            "total_errors": self.error_counter,
            "error_types": error_types,
            "root_causes": cause_types,
            "latest_reflection": self.reflection_memory[-1].reflection_id,
            "unresolved_count": sum(1 for r in self.reflection_memory if not r.resolved)
        }

    def export_reflections(self) -> List[Dict]:
        """导出反思记录"""
        return [
            {
                "reflection_id": r.reflection_id,
                "error_type": r.error_record.error_type.value,
                "root_cause": r.root_cause.hypothesis,
                "confidence": r.root_cause.confidence,
                "suggestion": r.suggestion,
                "resolved": r.resolved,
                "timestamp": r.timestamp
            }
            for r in self.reflection_memory
        ]

    def _get_step_detail(self, step_id: str) -> Dict:
        """从执行轨迹中查找步骤详情"""
        step = self.causality_graph.nodes.get(step_id)
        if step:
            return {
                "id": step.step_id,
                "operation": step.operation,
                "inputs": step.inputs,
                "outputs": step.outputs,
                "duration_ms": step.duration_ms,
                "timestamp": step.timestamp
            }
        return {"id": step_id, "operation": "unknown", "inputs": {}, "outputs": {}, "duration_ms": 0, "timestamp": 0}

    def _generate_timestamp_filename(self) -> str:
        """生成时间戳文件名"""
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def reflect_to_markdown(self, reflection: Reflection) -> str:
        """将单个反思分析路径生成为 Markdown 文档内容"""
        md_lines = []
        dt = datetime.fromtimestamp(reflection.timestamp)

        md_lines.append("# 反思分析报告")
        md_lines.append("")
        md_lines.append(f"**生成时间**: {dt.strftime('%Y-%m-%d %H:%M:%S')}")
        md_lines.append(f"**反思ID**: `{reflection.reflection_id}`")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## 1. 错误信息")
        md_lines.append("")
        md_lines.append(f"- **预期结果**: `{reflection.error_record.expected}`")
        md_lines.append(f"- **实际结果**: `{reflection.error_record.actual}`")
        md_lines.append(f"- **错误步骤 ID**: `{reflection.error_record.error_step_id}`")
        md_lines.append(f"- **错误类型**: `{reflection.error_record.error_type.value}`")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## 2. 执行轨迹回溯")
        md_lines.append("")
        md_lines.append("从错误步骤开始，反向追溯依赖链：")
        md_lines.append("")

        affected_chain = reflection.backtrack_result.affected_steps
        if affected_chain:
            md_lines.append("```")
            for idx, step_id in enumerate(affected_chain):
                step_detail = self._get_step_detail(step_id)
                suspicion = reflection.backtrack_result.suspicion_scores.get(step_id, 0)
                md_lines.append(f"{idx+1}. **{step_detail['operation']}** (`{step_id}`)")
                md_lines.append(f"   - 输入: `{json.dumps(step_detail['inputs'], ensure_ascii=False)[:100]}`")
                md_lines.append(f"   - 输出: `{json.dumps(step_detail['outputs'], ensure_ascii=False)[:100]}`")
                md_lines.append(f"   - 嫌疑分数: `{suspicion:.2f}`")
                md_lines.append("")
            md_lines.append("```")
        else:
            md_lines.append("*（无依赖链数据）*")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## 3. 根因分析")
        md_lines.append("")
        md_lines.append(f"- **假设**: {reflection.root_cause.hypothesis}")
        md_lines.append(f"- **置信度**: `{reflection.root_cause.confidence:.2%}`")
        md_lines.append(f"- **根因类型**: `{reflection.root_cause.cause_type.value}`")
        md_lines.append("")
        md_lines.append("**证据链**:")
        if reflection.root_cause.evidence:
            for evidence in reflection.root_cause.evidence:
                md_lines.append(f"- {evidence}")
        else:
            md_lines.append("- （无证据）")
        md_lines.append("")
        md_lines.append("**影响组件**:")
        if reflection.root_cause.affected_components:
            for comp in reflection.root_cause.affected_components:
                md_lines.append(f"- `{comp}`")
        else:
            md_lines.append("- （无受影响组件）")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## 4. 反思结论与建议")
        md_lines.append("")
        md_lines.append(f"> {reflection.suggestion}")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## 5. 执行摘要")
        md_lines.append("")
        md_lines.append("| 指标 | 值 |")
        md_lines.append("|------|-----|")
        md_lines.append(f"| 受影响步骤数 | `{len(affected_chain)}` |")
        md_lines.append(f"| 关键路径长度 | `{len(reflection.backtrack_result.critical_path)}` |")
        md_lines.append(f"| 已解决 | `{'是' if reflection.resolved else '否'}` |")
        if reflection.resolved:
            md_lines.append(f"| 解决备注 | {reflection.resolution_notes} |")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## 6. Mermaid 因果图")
        md_lines.append("")
        md_lines.append("```mermaid")
        md_lines.append("graph TD")
        md_lines.append("    Start([开始]) --> ErrorStep[错误步骤]")
        md_lines.append("    ErrorStep --> Backtrack[回溯分析]")
        for i, step_id in enumerate(affected_chain[:-1]):
            step_detail = self._get_step_detail(step_id)
            md_lines.append(f"    {step_id}[{step_detail['operation']}] --> |依赖| {affected_chain[i+1]}")
        md_lines.append("    Backtrack --> RootCause[根因分析]")
        md_lines.append("    RootCause --> Suggestion[修正建议]")
        md_lines.append("    Suggestion --> End([结束])")
        md_lines.append("```")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("*此报告由反思引擎自动生成*")

        return "\n".join(md_lines)

    def save_reflection_as_md(self, reflection: Reflection,
                             save_dir: str = None) -> str:
        """将反思分析路径保存为 Markdown 文件"""
        if save_dir is None:
            save_dir = str(REFLECTIONS_DIR)
        os.makedirs(save_dir, exist_ok=True)

        error_type = reflection.error_record.error_type.value
        timestamp = self._generate_timestamp_filename()
        filename = f"reflection_{timestamp}_{error_type}_{reflection.reflection_id}.md"
        filepath = os.path.join(save_dir, filename)

        md_content = self.reflect_to_markdown(reflection)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(md_content)

        return filepath

    def export_all_reflections_as_md(self,
                                    save_dir: str = None) -> List[str]:
        """批量导出所有反思记录为 Markdown 文件"""
        if save_dir is None:
            save_dir = str(REFLECTIONS_DIR)
        os.makedirs(save_dir, exist_ok=True)
        saved_files = []

        for reflection in self.reflection_memory:
            filepath = self.save_reflection_as_md(reflection, save_dir)
            saved_files.append(filepath)

        return saved_files

    def export_latest_reflection_as_md(self,
                                      save_dir: str = None) -> Optional[str]:
        """导出最新反思为 Markdown 文件"""
        if save_dir is None:
            save_dir = str(REFLECTIONS_DIR)
        if not self.reflection_memory:
            return None

        latest = self.reflection_memory[-1]
        return self.save_reflection_as_md(latest, save_dir)

    def reflect_and_save(self, expected: Any, actual: Any,
                        error_step_id: str, context: Dict = None,
                        save_dir: str = None) -> Optional[Reflection]:
        """执行反思并自动保存 Markdown 报告"""
        if save_dir is None:
            save_dir = str(REFLECTIONS_DIR)
        reflection = self.reflect(expected, actual, error_step_id, context)

        if reflection:
            filepath = self.save_reflection_as_md(reflection, save_dir)
            print(f"📄 反思报告已保存: {filepath}")

        return reflection


class SelfReflectingExecutor(BaseModule):
    """
    带反思能力的执行器
    将反思引擎集成到工作流执行中
    """

    def __init__(self):
        super().__init__(name='SelfReflectingExecutor')
        self.reflection_engine = ReflectionEngine()
        self.current_workflow = None
        self.workflow_steps: List[str] = []

    def execute_with_reflection(self, workflow_name: str,
                               params: Dict,
                               expected_output: Any = None,
                               save_md: bool = True) -> Dict:
        """带反思的执行"""
        start_time = time.time()
        step_id = self.reflection_engine.record_execution(
            operation=workflow_name,
            inputs=params,
            outputs={},
            duration_ms=0
        )

        self.workflow_steps.append(step_id)
        self.current_workflow = workflow_name

        result = {
            "status": "success",
            "workflow": workflow_name,
            "params": params,
            "step_id": step_id
        }

        result_time = (time.time() - start_time) * 1000

        if expected_output is not None:
            reflection = self.reflection_engine.reflect(
                expected=expected_output,
                actual=result,
                error_step_id=step_id,
                context={"workflow": workflow_name, "params": params}
            )

            if reflection:
                result["reflection"] = {
                    "reflection_id": reflection.reflection_id,
                    "error_type": reflection.error_record.error_type.value,
                    "root_cause": reflection.root_cause.hypothesis,
                    "confidence": reflection.root_cause.confidence,
                    "suggestion": reflection.suggestion
                }
                result["status"] = "error_with_reflection"

                if save_md:
                    filepath = self.reflection_engine.save_reflection_as_md(reflection)
                    result["md_report_path"] = filepath

        self.reflection_engine.causality_graph.nodes[step_id].outputs = result
        self.reflection_engine.causality_graph.nodes[step_id].duration_ms = result_time

        return result

    def link_last_steps(self):
        """链接最近的两个步骤"""
        if len(self.workflow_steps) >= 2:
            from_step = self.workflow_steps[-2]
            to_step = self.workflow_steps[-1]
            self.reflection_engine.link_execution(from_step, to_step)


if __name__ == "__main__":
    print("=" * 70)
    print("🧠 反思引擎 - 从错误中溯源与学习")
    print("=" * 70)

    executor = SelfReflectingExecutor()

    print("\n📝 模拟执行工作流...")

    result1 = executor.execute_with_reflection(
        "data_preprocessing",
        {"raw_data": [1, 2, 3]},
        expected_output={"processed": True}
    )
    print(f"   步骤1: {result1.get('status')}")
    if result1.get('md_report_path'):
        print(f"   📄 报告: {result1.get('md_report_path')}")

    result2 = executor.execute_with_reflection(
        "model_training",
        {"features": [1, 2, 3], "labels": [0, 1, 0]},
        expected_output={"accuracy": 0.95}
    )
    print(f"   步骤2: {result2.get('status')}")
    if result2.get('md_report_path'):
        print(f"   📄 报告: {result2.get('md_report_path')}")

    executor.link_last_steps()

    result3 = executor.execute_with_reflection(
        "model_inference",
        {"input": [1, 2]},
        expected_output={"prediction": 1}
    )
    print(f"   步骤3: {result3.get('status')}")
    if result3.get('md_report_path'):
        print(f"   📄 报告: {result3.get('md_report_path')}")

    executor.link_last_steps()

    print("\n🔍 反思结果:")
    summary = executor.reflection_engine.get_reflection_summary()
    print(f"   总反思次数: {summary.get('total_reflections', 0)}")
    print(f"   总错误次数: {summary.get('total_errors', 0)}")
    print(f"   错误类型分布: {summary.get('error_types', {})}")
    print(f"   根因分布: {summary.get('root_causes', {})}")
    print(f"   未解决数: {summary.get('unresolved_count', 0)}")

    print("\n📋 最新反思:")
    if executor.reflection_engine.reflection_memory:
        latest = executor.reflection_engine.reflection_memory[-1]
        print(f"   反思ID: {latest.reflection_id}")
        print(f"   错误类型: {latest.error_record.error_type.value}")
        print(f"   根因假设: {latest.root_cause.hypothesis}")
        print(f"   置信度: {latest.root_cause.confidence:.2%}")
        print(f"   修正建议: {latest.suggestion}")

        print("\n📄 导出最新反思为 Markdown:")
        md_path = executor.reflection_engine.export_latest_reflection_as_md()
        if md_path:
            print(f"   ✅ 已保存: {md_path}")

        print("\n📂 批量导出所有反思为 Markdown:")
        md_files = executor.reflection_engine.export_all_reflections_as_md()
        print(f"   ✅ 已导出 {len(md_files)} 个报告文件")
        for f in md_files:
            print(f"      - {f}")

    print("\n💾 导出反思记录:")
    exports = executor.reflection_engine.export_reflections()
    print(f"   记录条数: {len(exports)}")

    print("\n✅ 反思引擎演示完成")
