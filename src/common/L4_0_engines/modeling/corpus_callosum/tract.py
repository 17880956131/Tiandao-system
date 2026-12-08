# -*- coding: utf-8 -*-
"""
胼胝体纤维束 — 模型间信息传递的专用通道

每条 Tract 是一个按功能分类的通讯通道，负责:
- 编码/解码：在不同模型的表征空间间转换
- 门控：决定信息是否传递
- 传递：把信息从源半球传到目标半球

设计文档: docs/SYSTEM_TREE_ARCHITECTURE.md 第三章 3.3.4 节

8 条跨半球纤维束（参考设计文档 3.3.4 纤维束分类）:
- VisualTract          视觉纤维束   感知→认知（跨半球）
- AuditoryTract        听觉纤维束   感知→认知（跨半球）
- SemanticTract        语义纤维束   双向（跨半球）
- MotorTract           运动纤维束   认知→执行（跨半球）
- AttentionTract       注意纤维束   双向（跨半球）
- MemoryTract          记忆纤维束   双向（跨半球）
- AffectTract          情感纤维束   双向（跨半球）
- MetaCognitiveTract   元认知纤维束  双向（跨半球）

另有下纵束（InferiorLongitudinalTract，枕颞束）：
- 同侧半球内长程联络纤维束（枕叶→颞叶直达），不跨左右半球，
  让"看到的"与"记住了/认识的"直接对接。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)

# 传递方向常量
DIRECTION_BIDIRECTIONAL = "bidirectional"
DIRECTION_LEFT_TO_RIGHT = "left_to_right"
DIRECTION_RIGHT_TO_LEFT = "right_to_left"

# 合法方向集合
_VALID_DIRECTIONS = {
    DIRECTION_BIDIRECTIONAL,
    DIRECTION_LEFT_TO_RIGHT,
    DIRECTION_RIGHT_TO_LEFT,
}


class Tract(BaseModule):
    """纤维束基类 — 模型间信息传递的标准接口

    每条纤维束定义了:
    - name: 纤维束名称
    - direction: 传递方向（"bidirectional" | "left_to_right" | "right_to_left"）
    - gate_enabled: 是否启用门控

    子类应重写以下方法以实现具体语义:
    - encode(data): 编码（表征空间转换）
    - decode(data): 解码
    - gate(data): 门控判断（是否传递）

    用法:
        class MyTract(Tract):
            def encode(self, data):
                return {"encoded": data}
            def decode(self, data):
                return data["encoded"]
        tract = MyTract(name="my_tract")
        result = tract.forward(payload, direction="left_to_right")
    """

    def __init__(
        self,
        name: str,
        direction: str = DIRECTION_BIDIRECTIONAL,
        gate_enabled: bool = True,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config or {})

        if direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"无效方向: {direction}, 必须为 {sorted(_VALID_DIRECTIONS)}"
            )

        self.name: str = name
        self.direction: str = direction
        self.gate_enabled: bool = gate_enabled

        # 多数据流注册（按 skill_id 索引，支持工作流动态扩展）
        # 每个 dataflow 是一个 dict: {"encoder": fn, "decoder": fn, "gate": fn}
        # 设计文档: docs/design/脑区工作流动态扩展专项方案.md 5.2 节
        self._dataflows: Dict[str, Dict[str, Any]] = {}

        # 统计
        self._stats: Dict[str, int] = {
            "transmitted": 0,
            "blocked_by_gate": 0,
            "errors": 0,
        }

    # ── 编码/解码（子类重写）──────────────────────────────────

    def encode(self, data: Any) -> Any:
        """编码 — 表征空间转换

        默认实现：原样返回。子类应重写以实现具体的表征转换。
        """
        return data

    def decode(self, data: Any) -> Any:
        """解码 — 还原为对侧可理解的格式

        默认实现：原样返回。子类应重写以实现具体的解码。
        """
        return data

    # ── 门控 ──────────────────────────────────────────

    def gate(self, data: Any) -> bool:
        """门控判断 — 是否允许传递

        默认实现：返回 True（允许传递）。子类可重写以加入过滤逻辑。
        """
        return True

    # ── 方向检查 ──────────────────────────────────────────

    def allows_direction(self, direction: str) -> bool:
        """检查此纤维束是否允许指定方向的传递

        Args:
            direction: "left_to_right" 或 "right_to_left"

        Returns:
            是否允许
        """
        if self.direction == DIRECTION_BIDIRECTIONAL:
            return True
        return self.direction == direction

    # ── 传递 ──────────────────────────────────────────

    def forward(self, data: Any, direction: str) -> Any:
        """传递信息

        完整流程：方向检查 → 门控 → 编码 → 解码 → 返回结果

        Args:
            data: 要传递的数据
            direction: 传递方向 "left_to_right" 或 "right_to_left"

        Returns:
            传递后的数据；若被门控拦截或方向不允许，返回 None
        """
        # 方向检查
        if not self.allows_direction(direction):
            logger.debug(
                f"[胼胝体] 纤维束 {self.name} 拒绝方向 {direction} "
                f"(自身方向={self.direction})"
            )
            self._stats["blocked_by_gate"] += 1
            return None

        # 门控检查
        if self.gate_enabled:
            try:
                if not self.gate(data):
                    self._stats["blocked_by_gate"] += 1
                    logger.debug(
                        f"[胼胝体] 纤维束 {self.name} 门控拦截数据"
                    )
                    return None
            except Exception as e:
                self._stats["errors"] += 1
                logger.error(
                    f"[胼胝体] 纤维束 {self.name} 门控异常: {e}",
                    exc_info=True,
                )
                return None

        # 编码 → 解码
        try:
            encoded = self.encode(data)
            decoded = self.decode(encoded)
            self._stats["transmitted"] += 1
            return decoded
        except Exception as e:
            self._stats["errors"] += 1
            logger.error(
                f"[胼胝体] 纤维束 {self.name} 传递失败: {e}",
                exc_info=True,
            )
            return None

    # ── 多数据流注册（工作流动态扩展支持）──────────────────────

    def register_dataflow(
        self,
        skill_id: str,
        encoder: Optional[Any] = None,
        decoder: Optional[Any] = None,
        gate: Optional[Any] = None,
    ) -> None:
        """注册技能数据流（按 skill_id 索引）

        允许 WorkflowSkill 为某条纤维束注入自定义的 encode/decode/gate 逻辑，
        实现同一纤维束承载多种工作流语义。停用时调用 unregister_dataflow 注销。

        设计文档: docs/design/脑区工作流动态扩展专项方案.md 5.2 节

        Args:
            skill_id: 技能唯一标识
            encoder: 可选，自定义编码函数；None 则复用本纤维束的 encode
            decoder: 可选，自定义解码函数；None 则复用本纤维束的 decode
            gate: 可选，自定义门控函数；None 则复用本纤维束的 gate
        """
        if not skill_id:
            logger.warning(
                f"[胼胝体] 纤维束 {self.name} 拒绝注册空 skill_id 数据流"
            )
            return
        self._dataflows[skill_id] = {
            "encoder": encoder,
            "decoder": decoder,
            "gate": gate,
        }
        logger.debug(
            f"[胼胝体] 纤维束 {self.name} 注册数据流: {skill_id} "
            f"(当前共 {len(self._dataflows)} 个)"
        )

    def unregister_dataflow(self, skill_id: str) -> bool:
        """注销技能数据流

        Args:
            skill_id: 技能唯一标识

        Returns:
            True 表示注销成功；False 表示未找到
        """
        if skill_id in self._dataflows:
            self._dataflows.pop(skill_id, None)
            logger.debug(
                f"[胼胝体] 纤维束 {self.name} 注销数据流: {skill_id} "
                f"(剩余 {len(self._dataflows)} 个)"
            )
            return True
        return False

    def list_dataflows(self) -> List[str]:
        """列出所有已注册的 skill_id 数据流"""
        return list(self._dataflows.keys())

    def forward_with_skill(
        self,
        data: Any,
        direction: str,
        skill_id: str,
    ) -> Any:
        """按 skill_id 调用自定义数据流进行传递

        若该 skill_id 未注册数据流，则回退到默认 forward 行为。

        Args:
            data: 要传递的数据
            direction: 传递方向 "left_to_right" 或 "right_to_left"
            skill_id: 技能唯一标识

        Returns:
            传递后的数据；若被门控拦截或方向不允许，返回 None
        """
        # 方向检查
        if not self.allows_direction(direction):
            logger.debug(
                f"[胼胝体] 纤维束 {self.name} 拒绝方向 {direction} "
                f"(自身方向={self.direction})"
            )
            self._stats["blocked_by_gate"] += 1
            return None

        dataflow = self._dataflows.get(skill_id)
        if dataflow is None:
            # 回退到默认 forward
            return self.forward(data, direction)

        # 取自定义函数，None 则用本纤维束默认实现
        encoder_fn = dataflow.get("encoder") or self.encode
        decoder_fn = dataflow.get("decoder") or self.decode
        gate_fn = dataflow.get("gate") or self.gate

        # 门控检查
        if self.gate_enabled:
            try:
                if not gate_fn(data):
                    self._stats["blocked_by_gate"] += 1
                    logger.debug(
                        f"[胼胝体] 纤维束 {self.name} 数据流 {skill_id} "
                        f"门控拦截数据"
                    )
                    return None
            except Exception as e:
                self._stats["errors"] += 1
                logger.error(
                    f"[胼胝体] 纤维束 {self.name} 数据流 {skill_id} "
                    f"门控异常: {e}",
                    exc_info=True,
                )
                return None

        # 编码 → 解码
        try:
            encoded = encoder_fn(data)
            decoded = decoder_fn(encoded)
            self._stats["transmitted"] += 1
            return decoded
        except Exception as e:
            self._stats["errors"] += 1
            logger.error(
                f"[胼胝体] 纤维束 {self.name} 数据流 {skill_id} "
                f"传递失败: {e}",
                exc_info=True,
            )
            return None

    # ── 统计 ──────────────────────────────────────────

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def __repr__(self) -> str:
        return (
            f"Tract({self.name}, dir={self.direction}, "
            f"gate={self.gate_enabled})"
        )


# ── 8 条具体纤维束 ──────────────────────────────────────────


class VisualTract(Tract):
    """视觉纤维束 — 传递视觉特征、图像表征

    方向：感知→认知（right_to_left，从右半球感知侧到左半球认知侧）
    设计文档 3.3.3: 左半球=认知模型，右半球=感知模型
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="visual_tract",
            direction=DIRECTION_RIGHT_TO_LEFT,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        """编码视觉特征（占位实现）

        后续可接入真实的视觉表征转换逻辑。
        """
        if isinstance(data, dict):
            return {"visual_encoded": data}
        return {"visual_encoded": {"raw": data}}

    def decode(self, data: Any) -> Any:
        """解码为认知半球可理解的格式"""
        return data

    def gate(self, data: Any) -> bool:
        """门控：仅传递非空的视觉特征"""
        if data is None:
            return False
        if isinstance(data, dict) and not data:
            return False
        return True


class AuditoryTract(Tract):
    """听觉纤维束 — 传递声学特征、语音表征

    方向：感知→认知（right_to_left，从右半球感知侧到左半球认知侧）
    设计文档 3.3.3: 左半球=认知模型，右半球=感知模型
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="auditory_tract",
            direction=DIRECTION_RIGHT_TO_LEFT,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        """编码声学特征（占位实现）"""
        if isinstance(data, dict):
            return {"auditory_encoded": data}
        return {"auditory_encoded": {"raw": data}}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        if data is None:
            return False
        return True


class SemanticTract(Tract):
    """语义纤维束 — 传递语义向量、概念激活

    方向：双向（bidirectional）
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="semantic_tract",
            direction=DIRECTION_BIDIRECTIONAL,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        """编码语义信息（占位实现）"""
        return {"semantic": data}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        """门控：仅传递有语义内容的数据"""
        if data is None:
            return False
        return True


class MotorTract(Tract):
    """运动纤维束 — 传递动作指令、运动规划

    方向：认知→执行（left_to_right，从左半球认知侧到右半球执行侧）
    设计文档 3.3.3: 运动规划在右半球（感知模型），认知在左半球
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="motor_tract",
            direction=DIRECTION_LEFT_TO_RIGHT,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        """编码动作指令"""
        return {"motor_command": data}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        """门控：仅传递有效的动作指令"""
        if data is None:
            return False
        return True


class AttentionTract(Tract):
    """注意纤维束 — 传递注意力权重、聚焦位置

    方向：双向
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="attention_tract",
            direction=DIRECTION_BIDIRECTIONAL,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        return {"attention": data}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        return data is not None


class MemoryTract(Tract):
    """记忆纤维束 — 传递记忆检索结果、编码状态

    方向：双向
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="memory_tract",
            direction=DIRECTION_BIDIRECTIONAL,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        return {"memory": data}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        return data is not None


class AffectTract(Tract):
    """情感纤维束 — 传递价值评估、情绪状态

    方向：双向
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="affect_tract",
            direction=DIRECTION_BIDIRECTIONAL,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        return {"affect": data}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        return data is not None


class MetaCognitiveTract(Tract):
    """元认知纤维束 — 传递置信度、自我监控信号

    方向：双向
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="metacognitive_tract",
            direction=DIRECTION_BIDIRECTIONAL,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        return {"metacog": data}

    def decode(self, data: Any) -> Any:
        return data

    def gate(self, data: Any) -> bool:
        """元认知信号一般较弱但仍传递"""
        return data is not None


class InferiorLongitudinalTract(Tract):
    """下纵束（枕颞束 ILF）— 同侧半球内长程联络纤维束

    解剖背书：大脑中连接枕叶（视觉皮层）→颞叶（记忆/语义中枢）的
    同侧半球内长程联络纤维束。它让"看到的"与"记住了/认识的"直接
    对接，是物体识别、视觉记忆编码、语义关联的关键通路。

    与胼胝体纤维束的本质区别：
    - 胼胝体纤维束（VisualTract 等）：跨左右半球（left ↔ right），
      连接左右脑；
    - 下纵束：同侧内长程（枕→颞），不跨左右半球，直达记忆/语义中枢。

    方向处理：解剖上以下纵束以枕→颞（前向）为主，兼有颞→枕回传，
    故声明为双向（forward 优先）。因不跨左右半球，方向语义与胼胝体的
    left/right 无关；声明双向可避免 _infer_direction 对同侧传递默认
    判定为 left_to_right 的歧义。

    ⚠ 调用方式：因为不跨半球，不要走半球门控的 transmit(source, target)
    （其要求 source/target 为已注册且激活的左右半球）。应通过
    CorpusCallosum.get_tract("inferior_longitudinal").forward(data, ...)
    直达调用，将视觉特征真实投影进语义/记忆表征空间。

    真实表征转换（非占位）：
    - 视觉特征向量（feature_dim 128~2048）→ L2 归一化
    - 投影到语义记忆空间（semantic_dim=512，与 SemanticBridge d_model 对齐）
    - 再投影为记忆检索码（memory_dim=128），供记忆/语义组件直接消费
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = dict(config or {})
        super().__init__(
            name="inferior_longitudinal",
            direction=DIRECTION_BIDIRECTIONAL,
            gate_enabled=True,
            config=cfg,
        )
        # 语义记忆空间维度（与 SemanticBridge.d_model 对齐）
        self.semantic_dim: int = int(cfg.get("semantic_dim", 512))
        # 记忆检索码维度
        self.memory_dim: int = int(cfg.get("memory_dim", 128))
        # 投影矩阵确定性种子
        # [P444] 定性 OK_INTENTIONAL：本束（InferiorLongitudinalTract）为"确定性哈希随机投影"
        # —— 固定 _hash_seed + RandomState 生成 + 行归一化（_build_semantic_proj:617 /
        # _build_memory_proj:629）。投影矩阵为 numpy 常量、不注册 nn.Parameter、不进 autograd、
        # 无训练路径。类 docstring 已明言"真实表征转换（非占位）"，未声称可学习胼胝体连接。
        self._hash_seed: int = int(cfg.get("hash_seed", 20240823))
        # 语义投影：input_dim -> semantic_dim（按 input_dim 惰性缓存）
        self._semantic_proj_cache: Dict[int, np.ndarray] = {}
        # 记忆投影：semantic_dim -> memory_dim
        self._memory_proj: Optional[np.ndarray] = None

    def _build_semantic_proj(self, input_dim: int) -> np.ndarray:
        """构建/缓存 视觉→语义 投影矩阵（行归一化，避免数组玩具失度）"""
        cached = self._semantic_proj_cache.get(input_dim)
        if cached is not None:
            return cached
        rng = np.random.RandomState(self._hash_seed + input_dim)
        matrix = rng.randn(self.semantic_dim, input_dim).astype(np.float32)
        # 行归一化：保证投影是一个良态的（保持能量）表征转换
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8
        matrix = matrix / norms
        self._semantic_proj_cache[input_dim] = matrix
        return matrix

    def _build_memory_proj(self) -> np.ndarray:
        """构建 语义→记忆 投影矩阵（行归一化，按 semantic_dim 缓存）"""
        if self._memory_proj is not None:
            return self._memory_proj
        rng = np.random.RandomState(self._hash_seed + self.semantic_dim)
        matrix = rng.randn(
            self.memory_dim, self.semantic_dim).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8
        matrix = matrix / norms
        self._memory_proj = matrix
        return matrix

    @staticmethod
    def _to_vector(data: Any) -> Optional[np.ndarray]:
        """把任意视觉特征容器转为 float32 向量；无法识别则返回 None"""
        if data is None:
            return None
        # torch.Tensor -> numpy（若环境无 torch，仅走 duck-typing）
        if hasattr(data, "detach") and hasattr(data, "cpu"):  # tensor-like
            try:
                data = data.detach().cpu().numpy()
            except Exception as e:
                logger.warning("_to_vector 执行失败: %s", e)
                return None
        # dict：优先提取特征向量字段
        if isinstance(data, dict):
            for key in ("feature", "features", "visual_encoded",
                        "raw", "embedding", "tensor"):
                if key in data and data[key] is not None:
                    data = data[key]
                    break
            else:
                return None
        try:
            vec = np.asarray(data, dtype=np.float32).ravel()
        except Exception as e:
            logger.warning("_to_vector 执行失败: %s", e)
            return None
        if vec.size == 0:
            return None
        if not np.all(np.isfinite(vec)):
            return None
        return vec

    def encode(self, data: Any) -> Any:
        """真实编码：视觉特征向量 → 语义嵌入 + 记忆检索码

        完整流程：向量提取 → L2 归一化 → 语义投影 → 记忆投影 → 结构化输出。
        """
        vec = self._to_vector(data)
        if vec is None:
            return {
                "_tract": "inferior_longitudinal",
                "semantic_embedding": None,
                "memory_embedding": None,
                "visual_dim": 0,
                "origin": "visual",
            }
        # L2 归一化
        norm = np.linalg.norm(vec) + 1e-8
        vec = vec / norm
        try:
            # 视觉 → 语义空间
            semantic = self._build_semantic_proj(vec.shape[0]) @ vec
            semantic = semantic / (np.linalg.norm(semantic) + 1e-8)
            # 语义 → 记忆检索码
            memory = self._build_memory_proj() @ semantic
            memory = memory / (np.linalg.norm(memory) + 1e-8)
        except Exception as e:
            logger.warning("encode 执行失败: %s", e)
            return {
                "_tract": "inferior_longitudinal",
                "semantic_embedding": None,
                "memory_embedding": None,
                "visual_dim": int(vec.shape[0]),
                "origin": "visual",
            }
        return {
            "_tract": "inferior_longitudinal",
            "semantic_embedding": semantic.astype(np.float32),
            "memory_embedding": memory.astype(np.float32),
            "visual_dim": int(vec.shape[0]),
            "origin": "visual",
        }

    def decode(self, data: Any) -> Any:
        """解码：下纵束已完成跨表征转换，直接返回编码结构供下游消费"""
        return data

    def gate(self, data: Any) -> bool:
        """门控：仅传递有真实视觉特征的信号"""
        return self._to_vector(data) is not None


class SpikeTract(Tract):
    """脉冲纤维束 — 传递 SNN 脉冲输出、神经元激活状态

    方向：感知→认知（right_to_left，从右半球 SNN 到左半球认知意识矩阵）
    这是 SNNProcessor 和 ConsciousCognitiveMatrix 之间的专用连接通道。

    脉冲信号特点：
    - 稀疏：大多数时间步没有脉冲
    - 时序：脉冲时间携带信息
    - 能量：脉冲频率反映激活强度
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="spike_tract",
            direction=DIRECTION_RIGHT_TO_LEFT,
            gate_enabled=True,
            config=config,
        )
        self.min_spike_rate = (config or {}).get("min_spike_rate", 0.01)
        self.max_spike_rate = (config or {}).get("max_spike_rate", 1.0)

    def encode(self, data: Any) -> Any:
        """编码脉冲信号

        将 SNN 的脉冲输出转换为认知意识矩阵可理解的格式：
        - spike_counts: 各神经元脉冲计数
        - spike_rates: 脉冲频率
        - spike_timings: 脉冲时间序列
        - activation_energy: 激活能量
        """
        if isinstance(data, dict):
            spike_counts = data.get("spike_counts", data.get("counts", []))
            spike_rates = data.get("spike_rates", data.get("rates", []))
            spike_timings = data.get("spike_timings", data.get("timings", []))
            activation_energy = data.get("energy", 0.0)

            return {
                "spike_counts": spike_counts,
                "spike_rates": spike_rates,
                "spike_timings": spike_timings,
                "activation_energy": activation_energy,
                "timestamp": data.get("timestamp"),
            }

        if isinstance(data, (list, tuple)):
            return {
                "spike_counts": data,
                "spike_rates": [],
                "spike_timings": [],
                "activation_energy": float(len(data)) if data else 0.0,
            }

        return {
            "spike_counts": [],
            "spike_rates": [],
            "spike_timings": [],
            "activation_energy": float(data) if data else 0.0,
        }

    def decode(self, data: Any) -> Any:
        """解码为认知意识矩阵可直接使用的格式"""
        if isinstance(data, dict):
            return {
                "spike_features": data.get("spike_counts", []),
                "energy": data.get("activation_energy", 0.0),
                "rates": data.get("spike_rates", []),
            }
        return data

    def gate(self, data: Any) -> bool:
        """门控：仅传递有意义的脉冲信号

        过滤条件：
        - 非空
        - 激活能量 > 0
        - 脉冲率在有效范围内
        """
        if data is None:
            return False

        if isinstance(data, dict):
            energy = data.get("activation_energy", 0.0)
            if energy <= 0:
                return False
            rates = data.get("spike_rates", [])
            if rates:
                avg_rate = sum(rates) / len(rates)
                if avg_rate < self.min_spike_rate or avg_rate > self.max_spike_rate:
                    return False
        else:
            if not data:
                return False

        return True


class BuilderResultTract(Tract):
    """构建结果纤维束 — 左脑构建者 → 右脑审查者

    方向：left_to_right（L→R 单向传递）
    传递内容：组装结果（state_dict + 架构配置 + 激活报告 + 时间戳）

    特点：
    - 单方向：只允许左脑→右脑（防止审查反馈污染构建通道）
    - 大包络：允许大型 state_dict 传递，不做空 None 过滤
    - 门控：非空即通过（构建任务可能产生大型对象，需保守放行）

    设计文档: docs/design/双脑体工作流分工专项方案.md §四 Phase 1
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="builder_result",
            direction=DIRECTION_LEFT_TO_RIGHT,
            gate_enabled=True,
            config=config,
        )

    def encode(self, data: Any) -> Any:
        """编码：给构建结果打标签，方便右脑区分来源"""
        if isinstance(data, dict):
            wrapped = dict(data)
            wrapped.setdefault("_tract", "builder_result")
            wrapped.setdefault("_direction", "left_to_right")
            return wrapped
        return {"_tract": "builder_result", "payload": data}

    def decode(self, data: Any) -> Any:
        """解码：还原为原始构建结果"""
        if isinstance(data, dict) and data.get("_tract") == "builder_result":
            if "payload" in data and len(data) == 3:
                return data["payload"]
            unwrapped = {k: v for k, v in data.items()
                         if k not in ("_tract", "_direction")}
            if len(unwrapped) == 1 and "payload" in unwrapped:
                return unwrapped["payload"]
            return unwrapped
        return data

    def gate(self, data: Any) -> bool:
        """构建结果通道 — 非空即通过（大包络门控）"""
        if data is None:
            return False
        if isinstance(data, dict) and not data:
            return False
        return True


class ReviewerFeedbackTract(Tract):
    """审查反馈纤维束 — 右脑审查者 → 左脑构建者

    方向：right_to_left（R→L 单向传递）
    传递内容：审查评分、通过/失败标志、修正建议 dict、质量子项得分

    特点：
    - 单方向：只允许右脑→左脑（防止构建结果反向污染反馈通道）
    - 强结构：必须是 dict 且有 score/accepted 字段
    - 门控：score 字段缺失则阻断（要求结构化反馈最小集合）

    设计文档: docs/design/双脑体工作流分工专项方案.md §四 Phase 1
    """

    REQUIRED_FEEDBACK_KEYS = {"score", "accepted"}

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="reviewer_feedback",
            direction=DIRECTION_RIGHT_TO_LEFT,
            gate_enabled=True,
            config=config,
        )
        self.min_score_to_transmit: float = float(
            (config or {}).get("min_score_to_transmit", 0.0)
        )

    def encode(self, data: Any) -> Any:
        """编码：给反馈打 tract 标签，保护 score 字段类型"""
        if isinstance(data, dict):
            wrapped = dict(data)
            wrapped.setdefault("_tract", "reviewer_feedback")
            wrapped.setdefault("_direction", "right_to_left")
            # score 强制 float（防止比较时类型错误）
            if "score" in wrapped and wrapped["score"] is not None:
                try:
                    wrapped["score"] = float(wrapped["score"])
                except (TypeError, ValueError) as e:
                    logger.warning("encode 执行失败: %s", e)
                    wrapped["score"] = 0.0
            return wrapped
        return {
            "_tract": "reviewer_feedback",
            "payload": data,
            "score": 0.0,
            "accepted": False,
            "note": "non_dict_feedback_wrapped",
        }

    def decode(self, data: Any) -> Any:
        """解码：还原为原始审查反馈"""
        if isinstance(data, dict) and data.get("_tract") == "reviewer_feedback":
            if "payload" in data and set(data.keys()) == {
                "_tract", "payload", "score", "accepted", "note"
            } and data.get("note") == "non_dict_feedback_wrapped":
                return data["payload"]
            unwrapped = {k: v for k, v in data.items()
                         if k not in ("_tract", "_direction")}
            return unwrapped
        return data

    def gate(self, data: Any) -> bool:
        """审查反馈通道 — 要求 score+accepted 最小结构 + score≥阈值"""
        if not isinstance(data, dict):
            return False
        # 允许 encode 后带 _tract 的包裹形态，只需检查关键字段齐全
        has_required = all(k in data for k in self.REQUIRED_FEEDBACK_KEYS)
        if not has_required:
            # encode 包装但缺失字段 → 仍传递但记日志
            return data.get("_tract") == "reviewer_feedback"
        try:
            score = float(data["score"])
        except (TypeError, ValueError) as e:
            logger.warning("gate 执行失败: %s", e)
            return False
        if score < self.min_score_to_transmit:
            return False
        return True


# ── 纤维束注册表 ──────────────────────────────────────────

# 12 条标准纤维束的工厂映射
# （8 条跨半球核心 + spike + builder_result + reviewer_feedback
#  + 同侧长程联络下纵束 inferior_longitudinal）
STANDARD_TRACTS: Dict[str, type] = {
    "visual": VisualTract,
    "auditory": AuditoryTract,
    "semantic": SemanticTract,
    "motor": MotorTract,
    "attention": AttentionTract,
    "memory": MemoryTract,
    "affect": AffectTract,
    "metacognitive": MetaCognitiveTract,
    "spike": SpikeTract,
    "builder_result": BuilderResultTract,
    "reviewer_feedback": ReviewerFeedbackTract,
    "inferior_longitudinal": InferiorLongitudinalTract,
}


def create_standard_tracts() -> Dict[str, Tract]:
    """创建全部 12 条标准纤维束

    Returns:
        {纤维束名: Tract 实例}
    """
    return {name: cls() for name, cls in STANDARD_TRACTS.items()}
