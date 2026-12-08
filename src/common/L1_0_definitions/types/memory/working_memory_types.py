# -*- coding: utf-8 -*-
"""
working_memory_types — 结构化工作记忆类型定义（MEM1 参照专项 W1/W4/I1）

来源：docs/design/MEM1记忆推理协同机制专项方案.md
立项：2026-08-30

核心设计（参照 MEM1 `<IS>` 内部状态六字段）：
  - goal: 当前目标
  - confirmed_facts: 已确认事实
  - missing_info: 未解决/缺失信息
  - failed_attempts: 已失败尝试（避免重复）
  - constraints: 当前约束（硬条件）
  - next_action: 下一步行动计划

价值评分字段（F2 价值驱动遗忘的前置）：
  - importance: 重要性 (0-1)
  - confirmation_count: 被确认/引用次数
  - relevance_decay: 相关性衰减系数 (0-1，越高越新鲜)
  - created_at / last_accessed: 时间戳

记忆整合结果（I1 记忆整合融入信息流的前置）：
  - MemoryIntegrationResult: 脑区处理完输入后，对自身工作记忆 slot 的更新决策
  - SlotUpdateAction: 枚举 retain/modify/delete/create

设计原则：
  - 纯数据类，无业务逻辑，可序列化
  - 向后兼容：WorkingMemorySlot 可从 Dict 构造，也可导出为 Dict
  - 零训练：纯类型定义，不消耗训练资源
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


import logging
_logger = logging.getLogger(__name__)
class SlotUpdateAction(str, Enum):
    """工作记忆槽更新动作（I1 记忆整合决策）"""
    RETAIN = "retain"      # 保留不变
    MODIFY = "modify"      # 修改内容
    DELETE = "delete"      # 删除（主动遗忘）
    CREATE = "create"      # 新建


@dataclass
class WorkingMemorySlot:
    """结构化工作记忆槽（MEM1 `<IS>` 六字段 + 价值评分）

    对应 MEM1 内部状态的设计哲学：记忆不是历史的缩写，
    而是未来决策的充分状态。

    用法：
        slot = WorkingMemorySlot(
            goal="寻找论文A的作者",
            confirmed_facts={"year": "2022"},
            missing_info={"first_author": None},
            failed_attempts=["搜索标题无结果"],
            constraints={"max_results": 10},
            next_action="搜索论文标题+作者信息",
        )
        # 导出为 Dict（向后兼容）
        d = slot.to_dict()
        # 从 Dict 构造
        slot2 = WorkingMemorySlot.from_dict(d)
    """
    # ── MEM1 `<IS>` 六字段 ──
    goal: str = ""
    confirmed_facts: Dict[str, Any] = field(default_factory=dict)
    missing_info: Dict[str, Any] = field(default_factory=dict)
    failed_attempts: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    next_action: str = ""

    # ── 价值评分字段（F2 价值驱动遗忘前置）──
    importance: float = 0.5              # 重要性 (0-1)
    confirmation_count: int = 0           # 被确认/引用次数
    relevance_decay: float = 1.0          # 相关性衰减 (0-1，1.0=最新鲜)

    # ── 时间戳 ──
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    # ── 元数据 ──
    slot_id: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ── 第二阶段：关键事实保护（知乎文章"长上下文数值漂移导致Top-1翻转"问题应对）──
    # 参考：Level1Techs thr3e 实验——INT4 KV缓存在88k上下文时Top-1翻转率逼近50%，
    # 工具调用参数（如Cisco接口名GigabitEthernet0/0/1.201）单个token翻转即导致致命错误。
    # 天道系统应对：将目标约束、工具调用关键参数、已确认核心事实标记为 critical，
    # 在工作记忆压缩/修剪/整合时优先保护，防止数值漂移在关键位置累积放大。
    critical: bool = False                        # 关键事实标记（不被价值修剪淘汰）
    protected_fields: List[str] = field(default_factory=list)  # 受保护字段名（不被integrate覆盖）
    pending_tool_call: Optional[Dict[str, Any]] = None          # 待执行工具调用（含关键参数，执行前验证）

    def access(self) -> None:
        """标记访问（更新 last_accessed 和 relevance_decay）"""
        self.last_accessed = time.time()
        self.relevance_decay = min(1.0, self.relevance_decay + 0.1)

    def confirm(self) -> None:
        """标记被确认/引用（confirmation_count + 1，importance 微升）"""
        self.confirmation_count += 1
        self.importance = min(1.0, self.importance + 0.05)

    def decay(self, decay_rate: float = 0.05) -> None:
        """应用相关性衰减（每次时间步调用）"""
        self.relevance_decay = max(0.0, self.relevance_decay - decay_rate)

    def is_active(self, threshold: float = 0.1) -> bool:
        """判断 slot 是否仍活跃（relevance_decay 高于阈值）"""
        return self.relevance_decay > threshold

    def to_dict(self) -> Dict[str, Any]:
        """导出为 Dict（向后兼容旧 working_memory: Dict[str, Any]）"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkingMemorySlot":
        """从 Dict 构造（容错：忽略未知字段）"""
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    def summary(self) -> str:
        """简短摘要（用于日志/调试）"""
        parts = [f"goal={self.goal[:30]}"]
        if self.confirmed_facts:
            parts.append(f"facts={len(self.confirmed_facts)}")
        if self.missing_info:
            parts.append(f"missing={len(self.missing_info)}")
        if self.failed_attempts:
            parts.append(f"failed={len(self.failed_attempts)}")
        parts.append(f"imp={self.importance:.2f}")
        parts.append(f"decay={self.relevance_decay:.2f}")
        return " | ".join(parts)


@dataclass
class MemoryIntegrationResult:
    """记忆整合决策结果（I1：脑区处理完输入后对自身工作记忆的更新决策）

    对应 MEM1 的 (IS_t, query_t, info_t) → IS_{t+1} 整合过程。
    脑区输出不仅是下游信号，还包括对自身 working_memory slot 的更新决策。

    用法：
        result = MemoryIntegrationResult(
            created=[new_slot],
            modified=[(slot_id, updated_fields)],
            deleted=[slot_id_to_delete],
            retained=[slot_id_to_keep],
        )
    """
    created: List[WorkingMemorySlot] = field(default_factory=list)
    modified: List[tuple] = field(default_factory=list)  # (slot_id, updated_fields_dict)
    deleted: List[str] = field(default_factory=list)       # slot_id 列表
    retained: List[str] = field(default_factory=list)       # slot_id 列表
    reason: str = ""                                          # 决策原因（用于审计/调试）
    timestamp: float = field(default_factory=time.time)

    @property
    def total_actions(self) -> int:
        """总动作数"""
        return len(self.created) + len(self.modified) + len(self.deleted)

    def summary(self) -> str:
        """简短摘要"""
        parts = []
        if self.created:
            parts.append(f"created={len(self.created)}")
        if self.modified:
            parts.append(f"modified={len(self.modified)}")
        if self.deleted:
            parts.append(f"deleted={len(self.deleted)}")
        if self.retained:
            parts.append(f"retained={len(self.retained)}")
        if self.reason:
            parts.append(f"reason={self.reason[:50]}")
        return " | ".join(parts) if parts else "no_changes"


def compute_slot_value(
    slot: WorkingMemorySlot,
    current_goal: str = "",
    consciousness_level: float = 0.5,
    time_decay_rate: float = 0.01,
) -> float:
    """计算工作记忆槽的综合价值评分（F2 价值驱动遗忘的核心函数）

    评分公式：
      value = importance * (0.4 + 0.3 * relevance_decay + 0.2 * confirmation_bonus
              + 0.1 * goal_relevance) * consciousness_modifier

    其中：
      - importance: 槽自身的重要性 (0-1)
      - relevance_decay: 相关性衰减 (0-1，越高越新鲜)
      - confirmation_bonus: min(confirmation_count / 10, 1.0)，被多次确认的更有价值
      - goal_relevance: 当前目标与 slot.goal 的相关性（简单包含判断，0或1）
      - consciousness_modifier: 意识水平调制——高意识→保留倾向强（modifier高），
        低意识→遗忘倾向强（modifier低）。这是天道系统独有的维度，MEM1 无意识概念。

    Args:
        slot: 工作记忆槽
        current_goal: 当前目标（用于 goal_relevance 判断）
        consciousness_level: 意识水平 (0-1)，来自 WholeBrainState.consciousness_level
        time_decay_rate: 时间衰减率（每次调用应用一次衰减）

    Returns:
        float: 综合价值评分 (0-1)，越高越应该保留
    """
    # 应用时间衰减
    slot.decay(time_decay_rate)

    # 确认奖励：被多次确认/引用的记忆更有价值
    confirmation_bonus = min(slot.confirmation_count / 10.0, 1.0)

    # 目标相关性：当前目标与 slot.goal 的简单包含判断
    goal_relevance = 0.0
    if current_goal and slot.goal:
        cg = current_goal.lower()
        sg = slot.goal.lower()
        if cg in sg or sg in cg:
            goal_relevance = 1.0
        # 部分关键词匹配
        else:
            cg_words = set(cg.split())
            sg_words = set(sg.split())
            if cg_words and sg_words:
                overlap = len(cg_words & sg_words) / len(cg_words | sg_words)
                goal_relevance = overlap

    # 基础价值
    base_value = slot.importance * (
        0.4
        + 0.3 * slot.relevance_decay
        + 0.2 * confirmation_bonus
        + 0.1 * goal_relevance
    )

    # 意识水平调制（天道系统独有）：
    # 高意识 (1.0) → modifier = 1.2（保留倾向强，慢遗忘）
    # 低意识 (0.0) → modifier = 0.6（遗忘倾向强，快遗忘）
    # 中意识 (0.5) → modifier = 0.9
    consciousness_modifier = 0.6 + 0.6 * consciousness_level

    value = min(1.0, base_value * consciousness_modifier)
    return value


def prune_slots_by_value(
    slots: List[WorkingMemorySlot],
    max_slots: int = 20,
    current_goal: str = "",
    consciousness_level: float = 0.5,
    value_threshold: float = 0.15,
) -> tuple[List[WorkingMemorySlot], List[WorkingMemorySlot]]:
    """按价值评分修剪工作记忆槽列表（F2/F3 价值驱动截断）

    保留价值最高的 max_slots 个，且价值低于 value_threshold 的直接丢弃。
    对应 MEM1 的"策略性丢弃无关或冗余信息"。

    Args:
        slots: 工作记忆槽列表
        max_slots: 最大保留数量
        current_goal: 当前目标
        consciousness_level: 意识水平
        value_threshold: 最低保留阈值

    Returns:
        (kept_slots, pruned_slots): 保留的和被修剪的槽列表
    """
    if not slots:
        return [], []

    # ── 第二阶段：关键事实保护 ──
    # critical slot（目标约束、工具调用关键参数、已确认核心事实）不参与价值修剪，
    # 始终保留。参考知乎文章"长上下文数值漂移导致Top-1翻转"问题：
    # INT4 KV缓存在88k上下文时Top-1翻转率逼近50%，工具调用参数单个token翻转即致命。
    # 天道系统在工作记忆层面对关键事实做硬保护，防止压缩/修剪在关键位置引入误差。
    critical_slots = [s for s in slots if getattr(s, "critical", False)]
    normal_slots = [s for s in slots if not getattr(s, "critical", False)]

    # 计算每个普通 slot 的价值
    scored = [
        (compute_slot_value(s, current_goal, consciousness_level), s)
        for s in normal_slots
    ]

    # 过滤低于阈值的
    above_threshold = [(v, s) for v, s in scored if v >= value_threshold]

    # critical slot 占用保留名额的一半（至少保留所有 critical）
    critical_budget = len(critical_slots)
    normal_budget = max(0, max_slots - critical_budget)

    # 按价值降序排序，取前 normal_budget 个
    above_threshold.sort(key=lambda x: x[0], reverse=True)
    kept_normal = [s for _, s in above_threshold[:normal_budget]]
    pruned = [s for _, s in above_threshold[normal_budget:]]

    # 低于阈值的也算被修剪
    below_threshold = [s for v, s in scored if v < value_threshold]
    pruned.extend(below_threshold)

    # critical slot 始终保留，放在最前面
    kept = critical_slots + kept_normal

    return kept, pruned


# ═══════════════════════════════════════════════════════════════
# 第二阶段：长上下文数值漂移监控与工具调用验证
# 参考：知乎文章"AI本地部署不如官方版的元凶"——Level1Techs thr3e 实验
#   - INT4 KV缓存在88k上下文时Top-1翻转率逼近50%
#   - 注意力后端切换（FlashAttention2 vs Triton）导致工具调用参数翻转
#   - 734个依赖包每个都可能引入数值差异
# 天道系统应对：在工作记忆层面记录漂移指标 + 工具调用执行前参数验证
# ═══════════════════════════════════════════════════════════════

@dataclass
class NumericalDriftRecord:
    """数值漂移记录（长上下文中的 logit 翻转监控）

    对应 thr3e 实验中的"每隔32个token采样一次全词表logit，计算Top-1一致性"。
    天道系统在信息流编排中记录这些指标，当翻转率超过阈值时触发告警或降级。
    """
    timestamp: float = field(default_factory=time.time)
    context_length: int = 0                 # 当前上下文长度（token）
    top1_flip_rate: float = 0.0             # Top-1 翻转率 (0-1)
    kl_divergence: float = 0.0               # KL 散度（与基线对比）
    attention_backend: str = ""              # 注意力后端标识
    kv_cache_precision: str = ""             # KV 缓存精度（BF16/INT8/INT4）
    weight_quantization: str = ""            # 权重量化方案
    tensor_parallel: int = 1                  # 张量并行度
    affected_regions: List[str] = field(default_factory=list)  # 受影响脑区ID
    severity: str = "info"                    # info/warning/critical
    note: str = ""

    def is_critical(self, flip_threshold: float = 0.3) -> bool:
        """翻转率是否超过临界阈值（参考INT4在88k时逼近50%）"""
        return self.top1_flip_rate >= flip_threshold

    def summary(self) -> str:
        return (f"ctx={self.context_length} flip={self.top1_flip_rate:.3f} "
                f"kl={self.kl_divergence:.4f} kv={self.kv_cache_precision} "
                f"sev={self.severity}")


def verify_tool_call_params(
    slot: WorkingMemorySlot,
    generated_params: Dict[str, Any],
    strict_fields: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """工具调用参数验证（执行前二次确认，防止数值漂移导致的单个token翻转）

    对应 thr3e 实验中的关键案例：FlashAttention2 把 Cisco 接口名
    GigabitEthernet0/0/1.201 翻转为 GigabitEthernet0/1/4，导致后续工具调用全部错误。

    天道系统应对：工具调用参数在生成时写入 WorkingMemorySlot.pending_tool_call，
    执行前从工作记忆中读取验证，与当前生成的参数对比，不一致时触发告警。

    Args:
        slot: 包含 pending_tool_call 的工作记忆槽
        generated_params: 当前生成的工具调用参数
        strict_fields: 严格比对的字段名列表（默认比对所有字段）

    Returns:
        验证结果字典：
        - passed: bool，是否通过
        - mismatches: List[Dict]，不匹配字段列表 [{field, stored, generated, severity}]
        - action: str，建议动作（execute / warn / abort）
    """
    result = {"passed": True, "mismatches": [], "action": "execute"}

    stored = getattr(slot, "pending_tool_call", None)
    if not stored:
        # 无存储参数，直接通过（首次生成）
        return result

    fields_to_check = strict_fields or list(set(list(stored.keys()) + list(generated_params.keys())))

    for field in fields_to_check:
        stored_val = stored.get(field)
        gen_val = generated_params.get(field)

        if stored_val is None and gen_val is None:
            continue
        if stored_val == gen_val:
            continue

        # 判断严重程度：字符串类型且长度>3的参数（如接口名、路径、命令）翻转最致命
        severity = "critical" if (
            isinstance(stored_val, str) and isinstance(gen_val, str)
            and len(stored_val) > 3 and stored_val != gen_val
        ) else "warning"

        result["mismatches"].append({
            "field": field,
            "stored": stored_val,
            "generated": gen_val,
            "severity": severity,
        })

    if result["mismatches"]:
        result["passed"] = False
        critical_count = sum(1 for m in result["mismatches"] if m["severity"] == "critical")
        if critical_count > 0:
            result["action"] = "abort"  # 关键参数不匹配，中止执行并请求确认
        else:
            result["action"] = "warn"   # 非关键参数不匹配，告警但可执行

    return result


# ═══════════════════════════════════════════════════════════════
# T-03 技术债修复（2026-08-30）：数值漂移 logit 采样接口抽象层
# 参考：知乎文章"AI本地部署不如官方版的元凶"——thr3e 实验每隔32token采样全词表logit
# 目的：定义统一的 logit 采样接口，对接不同推理框架（vLLM/llama.cpp/自研推理引擎）
# ═══════════════════════════════════════════════════════════════

from abc import ABC, abstractmethod
from typing import Callable, Optional as Opt


class LogitSampler(ABC):
    """logit 采样器抽象基类（T-03 接口抽象）

    定义统一的 logit 采样接口，对接不同推理框架。
    参考 thr3e 实验方法：每隔 N 个 token 采样一次全词表 logit，
    计算 Top-1 一致性和 KL 散度。

    子类实现：
    - VllmLogitSampler: 对接 vLLM 推理框架
    - LlamaCppLogitSampler: 对接 llama.cpp 推理框架
    - PyTorchLogitSampler: 对接自研 PyTorch 推理引擎
    - MockLogitSampler: 测试用模拟采样器
    """

    @abstractmethod
    def sample_logits(self, input_ids: Any, context_length: int) -> Dict[str, Any]:
        """采样全词表 logit

        Args:
            input_ids: 输入 token IDs
            context_length: 当前上下文长度（token 数）

        Returns:
            包含 logits 和元数据的字典:
            - logits: 全词表 logit 张量 [vocab_size]
            - top1_token: Top-1 token ID
            - top1_prob: Top-1 token 概率
            - context_length: 上下文长度
            - backend: 推理后端标识
            - kv_cache_precision: KV 缓存精度
        """
        ...

    @abstractmethod
    def get_backend_info(self) -> Dict[str, Any]:
        """获取推理后端信息

        Returns:
            包含后端配置的字典:
            - attention_backend: 注意力后端
            - kv_cache_precision: KV 缓存精度
            - weight_quantization: 权重量化方案
            - tensor_parallel: 张量并行度
            - gpu_model: GPU 型号
        """
        ...


class PyTorchLogitSampler(LogitSampler):
    """PyTorch 模型 logit 采样器（默认实现）

    对接自研 PyTorch 推理引擎，通过 model 前向传播获取 logits。
    """

    def __init__(self, model: Any, tokenizer: Any = None,
                 attention_backend: str = "pytorch",
                 kv_cache_precision: str = "BF16",
                 weight_quantization: str = "BF16",
                 tensor_parallel: int = 1,
                 gpu_model: str = "unknown"):
        """初始化 PyTorch logit 采样器

        Args:
            model: PyTorch 模型
            tokenizer: 分词器（可选）
            attention_backend: 注意力后端标识
            kv_cache_precision: KV 缓存精度
            weight_quantization: 权重量化方案
            tensor_parallel: 张量并行度
            gpu_model: GPU 型号
        """
        self.model = model
        self.tokenizer = tokenizer
        self._backend_info = {
            "attention_backend": attention_backend,
            "kv_cache_precision": kv_cache_precision,
            "weight_quantization": weight_quantization,
            "tensor_parallel": tensor_parallel,
            "gpu_model": gpu_model,
        }

    def sample_logits(self, input_ids: Any, context_length: int) -> Dict[str, Any]:
        """通过模型前向传播采样 logits"""
        try:
            import torch
            with torch.no_grad():
                if isinstance(input_ids, torch.Tensor):
                    input_tensor = input_ids
                else:
                    input_tensor = torch.tensor([input_ids], dtype=torch.long)
                if input_tensor.dim() == 1:
                    input_tensor = input_tensor.unsqueeze(0)

                outputs = self.model(input_tensor)
                # 兼容不同模型输出格式
                if hasattr(outputs, 'logits'):
                    logits = outputs.logits[0, -1, :]  # 最后一个位置的 logits
                elif isinstance(outputs, tuple):
                    logits = outputs[0][0, -1, :]
                else:
                    logits = outputs[0, -1, :]

                probs = torch.softmax(logits, dim=-1)
                top1_prob, top1_token = torch.max(probs, dim=-1)

                return {
                    "logits": logits.cpu(),
                    "top1_token": int(top1_token.item()),
                    "top1_prob": float(top1_prob.item()),
                    "context_length": context_length,
                    **self._backend_info,
                }
        except Exception as e:
            return {
                "logits": None,
                "top1_token": None,
                "top1_prob": None,
                "context_length": context_length,
                "error": str(e),
                **self._backend_info,
            }

    def get_backend_info(self) -> Dict[str, Any]:
        return self._backend_info.copy()


class MockLogitSampler(LogitSampler):
    """测试用模拟 logit 采样器（T-03 接口测试用）

    生成模拟的 logit 数据，用于测试 DriftMonitor 和数值漂移监控逻辑。
    """

    def __init__(self, vocab_size: int = 32000, flip_rate: float = 0.1,
                 attention_backend: str = "mock",
                 kv_cache_precision: str = "BF16"):
        self.vocab_size = vocab_size
        self.flip_rate = flip_rate
        self._backend_info = {
            "attention_backend": attention_backend,
            "kv_cache_precision": kv_cache_precision,
            "weight_quantization": "BF16",
            "tensor_parallel": 1,
            "gpu_model": "mock",
        }
        self._base_token = 0

    def sample_logits(self, input_ids: Any, context_length: int) -> Dict[str, Any]:
        import random
        # 模拟 Top-1 翻转：以 flip_rate 概率改变 top1 token
        if random.random() < self.flip_rate:
            top1_token = random.randint(0, self.vocab_size - 1)
        else:
            top1_token = self._base_token
        self._base_token = top1_token
        return {
            "logits": None,  # 模拟采样器不返回真实 logits
            "top1_token": top1_token,
            "top1_prob": 0.9,
            "context_length": context_length,
            **self._backend_info,
        }

    def get_backend_info(self) -> Dict[str, Any]:
        return self._backend_info.copy()


class DriftMonitor:
    """数值漂移监控器（T-03 接口整合）

    整合 LogitSampler、漂移计算、BrainStateManager 记录，
    提供统一的数值漂移监控接口。

    用法:
        sampler = PyTorchLogitSampler(model, tokenizer)
        monitor = DriftMonitor(sampler, brain_state_manager)
        monitor.start()  # 开始监控
        # ... 推理过程中 ...
        monitor.sample_and_record(context_length=1000)  # 采样并记录
        monitor.check_threshold()  # 检查阈值
    """

    def __init__(self, sampler: LogitSampler,
                 brain_state_manager: Any = None,
                 sampling_interval: int = 32,
                 warning_threshold: float = 0.2,
                 critical_threshold: float = 0.4,
                 baseline_sampler: Opt[LogitSampler] = None):
        """初始化漂移监控器

        Args:
            sampler: logit 采样器（对接推理框架）
            brain_state_manager: BrainStateManager 实例（用于记录漂移，可选）
            sampling_interval: 采样间隔（token 数），参考 thr3e 实验为 32
            warning_threshold: 告警翻转率阈值
            critical_threshold: 临界翻转率阈值
            baseline_sampler: 基线采样器（用于计算 KL 散度，可选）
        """
        self.sampler = sampler
        self.brain_state_manager = brain_state_manager
        self.sampling_interval = sampling_interval
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.baseline_sampler = baseline_sampler
        self._sample_count = 0
        self._flip_count = 0
        self._last_top1_token = None
        self._history: List[Dict[str, Any]] = []

    def sample_and_record(self, input_ids: Any, context_length: int,
                          affected_regions: Opt[List[str]] = None,
                          note: str = "") -> Opt[NumericalDriftRecord]:
        """采样 logit 并记录数值漂移

        Args:
            input_ids: 输入 token IDs
            context_length: 当前上下文长度
            affected_regions: 受影响脑区 ID 列表
            note: 备注

        Returns:
            NumericalDriftRecord 或 None（采样失败时）
        """
        self._sample_count += 1

        # 采样当前 logits
        sample = self.sampler.sample_logits(input_ids, context_length)
        if sample.get("error"):
            return None

        # 计算 Top-1 翻转
        top1_token = sample.get("top1_token")
        is_flipped = False
        if self._last_top1_token is not None and top1_token is not None:
            is_flipped = top1_token != self._last_top1_token
            if is_flipped:
                self._flip_count += 1
        self._last_top1_token = top1_token

        # 计算翻转率（滑动窗口）
        flip_rate = self._flip_count / max(self._sample_count, 1)

        # 计算 KL 散度（如果有基线采样器和真实 logits）
        kl_divergence = 0.0
        if (self.baseline_sampler is not None
                and sample.get("logits") is not None):
            try:
                baseline = self.baseline_sampler.sample_logits(input_ids, context_length)
                if baseline.get("logits") is not None:
                    import torch
                    log_p = torch.log_softmax(sample["logits"], dim=-1)
                    q = torch.softmax(baseline["logits"], dim=-1)
                    kl_divergence = float(torch.sum(q * (torch.log(q) - log_p)).item())
            except Exception:
                kl_divergence = 0.0

        # 判断严重程度
        if flip_rate >= self.critical_threshold:
            severity = "critical"
        elif flip_rate >= self.warning_threshold:
            severity = "warning"
        else:
            severity = "info"

        # 创建漂移记录
        record = NumericalDriftRecord(
            context_length=context_length,
            top1_flip_rate=flip_rate,
            kl_divergence=kl_divergence,
            attention_backend=sample.get("attention_backend", ""),
            kv_cache_precision=sample.get("kv_cache_precision", ""),
            weight_quantization=sample.get("weight_quantization", ""),
            tensor_parallel=sample.get("tensor_parallel", 1),
            affected_regions=affected_regions or [],
            severity=severity,
            note=note,
        )

        self._history.append(record)

        # [P604 防泄露] 漂移历史无上限追加（仅在 reset() 清空）→ 长期运行内存持续增长。
        # 保底裁剪：只保留最近 100 条（get_history(limit) 读取端最多取 limit 条，
        # 100 覆盖全部默认读取场景；reset() 语义不受影响）。
        if len(self._history) > 100:
            self._history = self._history[-100:]

        # 记录到 BrainStateManager
        if self.brain_state_manager is not None:
            try:
                self.brain_state_manager.record_numerical_drift(
                    context_length=context_length,
                    top1_flip_rate=flip_rate,
                    kl_divergence=kl_divergence,
                    attention_backend=sample.get("attention_backend", ""),
                    kv_cache_precision=sample.get("kv_cache_precision", ""),
                    weight_quantization=sample.get("weight_quantization", ""),
                    tensor_parallel=sample.get("tensor_parallel", 1),
                    affected_regions=affected_regions,
                    note=note,
                )
            except Exception as e:
                _logger.debug("sample_and_record 操作失败: %s", e)  # L8 降级：记录失败不影响推理

        return record

    def check_threshold(self) -> Dict[str, Any]:
        """检查当前漂移率是否超过阈值

        Returns:
            {exceeded, max_flip_rate, avg_flip_rate, critical_count, recommendation}
        """
        if not self._history:
            return {"exceeded": False, "max_flip_rate": 0.0,
                    "avg_flip_rate": 0.0, "critical_count": 0,
                    "recommendation": "no_data"}

        recent = self._history[-10:]  # 最近10条
        flip_rates = [r.top1_flip_rate for r in recent]
        max_flip = max(flip_rates)
        avg_flip = sum(flip_rates) / len(flip_rates)
        critical_count = sum(1 for r in recent if r.severity == "critical")
        exceeded = max_flip >= self.critical_threshold

        if exceeded and critical_count > 0:
            recommendation = "立即降级到BF16 KV缓存 + 检查注意力后端一致性"
        elif exceeded:
            recommendation = "密切监控，准备降级方案"
        elif avg_flip > self.warning_threshold * 0.5:
            recommendation = "漂移趋势上升，建议检查量化配置"
        else:
            recommendation = "正常"

        return {
            "exceeded": exceeded,
            "max_flip_rate": max_flip,
            "avg_flip_rate": avg_flip,
            "critical_count": critical_count,
            "recommendation": recommendation,
        }

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取漂移历史记录"""
        return [
            {
                "timestamp": r.timestamp,
                "context_length": r.context_length,
                "top1_flip_rate": r.top1_flip_rate,
                "kl_divergence": r.kl_divergence,
                "kv_cache_precision": r.kv_cache_precision,
                "severity": r.severity,
                "note": r.note,
            }
            for r in self._history[-limit:]
        ]

    def reset(self) -> None:
        """重置监控状态"""
        self._sample_count = 0
        self._flip_count = 0
        self._last_top1_token = None
        self._history = []
