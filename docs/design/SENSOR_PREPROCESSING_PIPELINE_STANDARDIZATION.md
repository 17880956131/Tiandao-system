# 传感器数据预处理管道标准化方案

> **文档版本**：v1.0.0
> **发布日期**：2026-07-17
> **文档状态**：专项方案 · 待评审
> **维护者**：天道系统架构组
> **优先级**：P1

---

## 目录

1. [问题背景与现状分析](#1-问题背景与现状分析)
2. [目标与设计原则](#2-目标与设计原则)
3. [三层数据管道架构](#3-三层数据管道架构)
4. [预处理层详细设计](#4-预处理层详细设计)
5. [标准化数据格式规范](#5-标准化数据格式规范)
6. [与现有组件的整合方案](#6-与现有组件的整合方案)
7. [实施路线图](#7-实施路线图)
8. [预期收益与风险评估](#8-预期收益与风险评估)

---

## 1. 问题背景与现状分析

### 1.1 当前架构

当前传感器数据流存在**三层分散的预处理**：

```
传感器硬件
    ↓
UnifiedSensorPool (有 _preprocessors 字典，按 topic 注册)
    ↓
PerceptionSubscriptionManager (订阅分发，各模块独立回调)
    ↓
各脑区模块 (各自做自己的预处理)
```

### 1.2 现存问题

| 问题类别 | 具体表现 | 影响程度 |
|---------|---------|---------|
| **预处理分散化** | 三处预处理逻辑：UnifiedSensorPool、GlobalPreprocessor、各模块内部 | 🔴 高 |
| **数据格式不统一** | 图像：numpy (H,W,C) vs 张量 (C,H,W)；音频：采样率/长度不一；触觉：维度混乱 | 🔴 高 |
| **重复计算浪费** | 同一图像被多个模块各自做归一化、边缘检测等 | 🟡 中 |
| **时间同步缺失** | 多传感器数据无统一时间戳对齐机制 | 🟡 中 |
| **质量监控缺失** | 无法追踪预处理前后的数据质量变化 | 🟡 中 |
| **配置混乱** | 预处理参数散落在各处，无统一配置入口 | 🟡 中 |

### 1.3 现有组件盘点

| 组件 | 位置 | 功能 | 复用价值 |
|------|------|------|---------|
| UnifiedSensorPool | `L4_0_engines/hardware/sensors/sensor/pool/orchestrator.py` | 环形缓冲 + 发布订阅 + 按 topic 注册预处理器 | ✅ 高 - 作为数据池层 |
| GlobalPreprocessor | `L4_1_models/cognitive/processing/global_preprocessor.py` | 语言/视觉统一预处理 | ✅ 中 - 预处理逻辑可迁移 |
| PerceptionSubscriptionManager | `L4_0_engines/cognitive/perception/subscription.py` | 配置驱动的订阅管理 | ✅ 高 - 作为分发层 |

---

## 2. 目标与设计原则

### 2.1 核心目标

1. **格式统一**：所有传感器数据经过预处理后输出标准张量格式
2. **一次计算**：公共特征提取一次，多处复用，避免重复计算
3. **时间对齐**：多传感器数据按时间戳精准同步
4. **质量可观测**：预处理全链路可监控、可追溯
5. **配置集中**：所有预处理参数统一管理，支持热更新

### 2.2 设计原则

| 原则 | 说明 |
|------|------|
| **单一职责** | 预处理层只做数据标准化，不涉及认知处理 |
| **无状态性** | 预处理函数纯函数化，便于测试和并行 |
| **可插拔** | 预处理步骤可配置、可替换、可扩展 |
| **向后兼容** | 保留旧接口，逐步迁移，不破坏现有功能 |
| **性能优先** | 预处理延迟控制在推理延迟的 10% 以内 |

---

## 3. 三层数据管道架构

### 3.1 总体架构图

```
┌─────────────────────────────────────────────────────────────┐
│  L1: 传感器采集层 (Hardware Acquisition Layer)               │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐       │
│  │ 摄像头   │  │ 麦克风   │  │ 触觉    │  │ IMU    │       │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘       │
│       原始字节流 / 原始数组                                │
└───────────────┬─────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────┐
│  L2: 预处理管道层 (Preprocessing Pipeline Layer)            │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  预处理管道编排器 (PreprocessingPipelineOrchestrator)│   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │   │
│  │  │ 质量检查  │ │ 格式转换  │ │ 时间对齐  │ │ 特征提 │ │   │
│  │  │          │ │          │ │          │ │ 取缓存 │ │   │
│  │  └──────────┘ └──────────┘ └──────────┘ └────────┘ │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  输出: 标准化张量 (统一维度、统一格式、带时间戳、带质量分)    │
└───────────────┬─────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────┐
│  L3: 统一数据池层 (Unified Data Pool Layer)                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  UnifiedSensorPool (环形缓冲 + 发布订阅 + 历史回放)   │   │
│  └─────────────────────────────────────────────────────┘   │
└───────────────┬─────────────────────────────────────────────┘
                │
                ▼
        认知模型 / 各脑区模块
```

### 3.2 各层职责划分

| 层级 | 职责 | 输入 | 输出 |
|------|------|------|------|
| **L1 采集层** | 硬件驱动、原始数据采集 | 硬件信号 | 原始字节/数组 + 硬件时间戳 |
| **L2 预处理层** | 质量检查、格式标准化、时间对齐、公共特征提取 | 原始数据 | 标准化张量 + 质量评分 + 对齐时间戳 |
| **L3 数据池层** | 缓冲存储、发布订阅、历史回放 | 标准化数据 | 订阅回调 / 拉取接口 |

---

## 4. 预处理层详细设计

### 4.1 预处理管道编排器

```python
class PreprocessingPipelineOrchestrator:
    """
    预处理管道编排器 — 所有传感器数据的统一预处理入口
    
    设计模式: 管道-过滤器 (Pipes and Filters)
    - 每个预处理步骤是一个独立的 Filter
    - 数据按顺序流过所有注册的 Filter
    - 支持动态增删 Filter
    """
    
    def __init__(self, config: PreprocessingConfig):
        self._pipelines: Dict[str, List[PreprocessingFilter]] = {}
        self._feature_cache: FeatureCache = FeatureCache()
        self._quality_monitor: QualityMonitor = QualityMonitor()
        
    def process(self, topic: str, raw_data: SensorFrame) -> StandardizedFrame:
        """
        执行完整预处理管道
        
        Args:
            topic: 传感器主题
            raw_data: 原始传感器帧
            
        Returns:
            StandardizedFrame: 标准化后的帧
        """
        pipeline = self._pipelines.get(topic, [])
        frame = StandardizedFrame.from_raw(raw_data)
        
        for filter_step in pipeline:
            frame = filter_step.apply(frame)
            
        # 质量检查
        frame.quality_score = self._quality_monitor.assess(frame)
        
        # 公共特征缓存
        self._feature_cache.cache_if_needed(frame)
        
        return frame
```

### 4.2 标准预处理步骤（按模态）

#### 视觉模态 (camera/rgb)

| 步骤 | 操作 | 输入 | 输出 | 可配置 |
|------|------|------|------|--------|
| 1 | 尺寸统一 (resize) | (H,W,C) uint8 | (target_H, target_W, C) uint8 | ✅ 目标尺寸 |
| 2 | 通道顺序转换 | (H,W,C) | (C,H,W) | - |
| 3 | 归一化 | uint8 [0,255] | float32 [0,1] | ✅ 归一化方式 |
| 4 | 质量评估 | - | quality_score (0-1) | - |
| 5 | 公共特征提取 (可选) | 图像张量 | 边缘图、颜色直方图等 | ✅ 特征列表 |

#### 音频模态 (audio/raw)

| 步骤 | 操作 | 输入 | 输出 | 可配置 |
|------|------|------|------|--------|
| 1 | 重采样 | 任意采样率 | target_sr (如 16kHz) | ✅ 目标采样率 |
| 2 | 长度统一 | 任意长度 | target_len (如 1600 点) | ✅ 目标长度 |
| 3 | 归一化 | int16 [-32768, 32767] | float32 [-1, 1] | ✅ 归一化方式 |
| 4 | 质量评估 | - | quality_score (0-1) | - |
| 5 | 频谱特征 (可选) | 波形 | MFCC、梅尔频谱图 | ✅ 特征列表 |

#### 触觉模态 (touch/coord)

| 步骤 | 操作 | 输入 | 输出 | 可配置 |
|------|------|------|------|--------|
| 1 | 维度对齐 | 任意维度 | target_dim (如 64) | ✅ 目标维度 |
| 2 | 归一化 | 原始值 | float32 [0,1] 或 [-1,1] | ✅ 归一化范围 |
| 3 | 质量评估 | - | quality_score (0-1) | - |

### 4.3 多传感器时间对齐机制

```python
class TimeAlignmentManager:
    """
    多传感器时间对齐管理器
    
    策略:
    1. 硬件时间戳优先（如果传感器支持）
    2. 系统接收时间戳作为补充
    3. 按时间窗口（如 50ms）聚合多模态数据
    4. 支持插值对齐（可选）
    """
    
    def get_synced_window(self, 
                          center_time: float,
                          window_ms: float = 50.0,
                          modalities: List[str] = None) -> Dict[str, StandardizedFrame]:
        """
        获取指定时间窗口内的同步多模态数据
        
        Args:
            center_time: 中心时间戳
            window_ms: 窗口大小（毫秒）
            modalities: 需要的模态列表，None 表示全部
            
        Returns:
            各模态最新帧的字典
        """
        pass
```

### 4.4 公共特征缓存机制

```python
class FeatureCache:
    """
    公共特征缓存 — 避免重复计算
    
    策略:
    - 以 (topic, timestamp, feature_type) 为 key
    - LRU 缓存，容量可配置
    - TTL 自动过期
    """
    
    def get(self, topic: str, timestamp: float, feature_type: str) -> Optional[torch.Tensor]:
        pass
        
    def put(self, topic: str, timestamp: float, 
            feature_type: str, feature: torch.Tensor):
        pass
```

---

## 5. 标准化数据格式规范

### 5.1 StandardizedFrame 数据结构

```python
@dataclass
class StandardizedFrame:
    """标准化传感器帧 — 所有脑区模块的统一输入格式"""
    
    # 基本信息
    topic: str              # 传感器主题，如 "camera/rgb"
    modality: ModalityType  # 模态类型: VISUAL / AUDIO / SOMATOSENSORY / ...
    source: str             # 数据源标识，如 "camera_0"
    sequence_id: int        # 序列号（单调递增）
    
    # 时间戳（三重时间戳）
    hardware_timestamp: float   # 硬件采集时间（如果支持）
    system_timestamp: float     # 系统接收时间
    aligned_timestamp: float    # 对齐后的时间戳（用于多模态同步）
    
    # 数据（张量格式）
    data: torch.Tensor      # 主数据张量，shape 和 dtype 按模态规范
    data_shape: Tuple[int]  # 数据形状（冗余但便于快速检查）
    dtype: str              # 数据类型字符串表示
    
    # 质量信息
    quality_score: float    # 数据质量评分 (0.0 - 1.0)
    quality_flags: List[str] # 质量标记，如 ["overexposed", "noisy"]
    
    # 公共特征（可选，按需填充）
    features: Dict[str, torch.Tensor]  # 预提取的公共特征
    
    # 元数据
    metadata: Dict[str, Any]  # 原始元数据透传
```

### 5.2 各模态张量规范

| 模态 | 张量形状 | dtype | 值范围 | 示例 |
|------|---------|-------|--------|------|
| **视觉 (RGB)** | (3, H, W) | float32 | [0.0, 1.0] | (3, 64, 64) |
| **视觉 (灰度)** | (1, H, W) | float32 | [0.0, 1.0] | (1, 64, 64) |
| **音频 (波形)** | (1, N) | float32 | [-1.0, 1.0] | (1, 1600) |
| **音频 (梅尔谱)** | (1, F, T) | float32 | [-∞, +∞] (dB) | (1, 80, 100) |
| **触觉** | (D,) | float32 | [-1.0, 1.0] | (64,) |
| **IMU (加速度)** | (3,) | float32 | [-∞, +∞] | (3,) |
| **IMU (陀螺仪)** | (3,) | float32 | [-∞, +∞] | (3,) |

---

## 6. 与现有组件的整合方案

### 6.1 整合策略

采用**渐进式迁移**策略，分三个阶段：

#### 阶段 1：接入层（不破环现有逻辑）
- 在 UnifiedSensorPool 的 push() 之前插入预处理管道
- 保留旧的 register_preprocessor() 接口，内部转发到新管道
- 增加 get_standardized() 新接口，返回标准化帧

#### 阶段 2：迁移层（各模块逐步切换）
- 各脑区模块新增 consume_standardized() 方法
- 旧的回调方法标记为 deprecated
- 提供适配器，旧模块也能消费新格式

#### 阶段 3：统一层（全面切换）
- 所有模块切换到标准化帧
- 删除旧的预处理代码
- 统一性能监控和质量追踪

### 6.2 对 UnifiedSensorPool 的改造

```python
class UnifiedSensorPool:
    # --- 新增 ---
    def push_standardized(self, topic: str, raw_data: Any, ...) -> int:
        """
        新接口：经过预处理管道标准化后再入池
        """
        # 1. 经过预处理管道
        std_frame = self._preprocessing_pipeline.process(topic, raw_data, ...)
        
        # 2. 入池（原有逻辑）
        with self._lock:
            buffer = self._buffers.setdefault(topic, deque(maxlen=self._max_buffer))
            buffer.append(std_frame)
            ...
            
        return std_frame.sequence_id
    
    def get_standardized(self, topic: str) -> Optional[StandardizedFrame]:
        """获取最新的标准化帧"""
        buffer = self._buffers.get(topic)
        if buffer:
            return buffer[-1]
        return None
    
    # --- 保留（向后兼容）---
    def push(self, topic: str, data: Any, ...) -> int:
        """旧接口：直接推入原始数据（内部自动转标准化格式）"""
        # 内部调用 push_standardized
        return self.push_standardized(topic, data, ...)
    
    def register_preprocessor(self, topic: str, processor: Callable):
        """旧接口：注册预处理器（迁移到新管道中）"""
        # 将旧处理器包装成 Filter 加入管道
        self._preprocessing_pipeline.add_legacy_filter(topic, processor)
```

---

## 7. 实施路线图

### 阶段 1：基础框架（预计 2-3 天）

| 任务 | 说明 | 产出 |
|------|------|------|
| StandardizedFrame 定义 | 数据结构 + 各模态规范 | 类型定义文件 |
| 预处理管道编排器 | 核心框架 + Filter 基类 | orchestrator.py |
| 视觉预处理 Filter | resize + 归一化 + 通道转换 | visual_filters.py |
| 音频预处理 Filter | 重采样 + 长度统一 + 归一化 | audio_filters.py |
| 触觉预处理 Filter | 维度对齐 + 归一化 | touch_filters.py |

### 阶段 2：整合接入（预计 1-2 天）

| 任务 | 说明 | 产出 |
|------|------|------|
| UnifiedSensorPool 改造 | 接入预处理管道，保留旧接口 | 修改 orchestrator.py |
| 质量监控模块 | 质量评分 + 指标上报 | quality_monitor.py |
| 配置文件 | 预处理参数统一配置 | preprocessing.yaml |
| 单元测试 | 各 Filter 的单测 | tests/ |

### 阶段 3：高级特性（预计 2-3 天）

| 任务 | 说明 | 产出 |
|------|------|------|
| 时间对齐管理器 | 多传感器同步 | time_alignment.py |
| 公共特征缓存 | LRU 缓存 + TTL | feature_cache.py |
| 性能优化 | 批处理 + 异步预处理 | optimization |
| 监控仪表盘 | 预处理延迟 + 质量趋势 | 集成到现有监控 |

### 阶段 4：全面迁移（按需）

| 任务 | 说明 |
|------|------|
| 各模块逐步切换 | 各脑区模块改用标准化帧 |
| 旧代码清理 | 删除冗余预处理逻辑 |
| 文档更新 | 统一接口规范 |

---

## 8. 预期收益与风险评估

### 8.1 预期收益

| 收益 | 量化估算 | 说明 |
|------|---------|------|
| **推理速度提升** | 20-30% | 消除重复的归一化和特征提取 |
| **数据一致性** | 100% 统一 | 所有模块接收相同格式的数据 |
| **调试效率** | 提升 50% | 统一的数据格式和质量标记 |
| **多模态融合质量** | 显著提升 | 精准的时间对齐 |
| **代码可维护性** | 提升 40% | 预处理逻辑集中管理 |

### 8.2 风险评估

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| 预处理延迟增加 | 中 | 高 | 基准测试 + 异步预处理 + 关键路径优化 |
| 向后兼容问题 | 低 | 中 | 完整的旧接口适配 + 逐步迁移 |
| 配置复杂度上升 | 中 | 低 | 合理的默认值 + 文档完善 |
| 内存占用增加 | 低 | 中 | 特征缓存容量限制 + LRU 淘汰 |

---

## 附录

### A. 相关文件索引

| 文件 | 路径 | 说明 |
|------|------|------|
| 传感器池 | `src/common/L4_0_engines/hardware/sensors/sensor/pool/orchestrator.py` | 现有 UnifiedSensorPool |
| 全局预处理器 | `src/common/L4_1_models/cognitive/processing/global_preprocessor.py` | 现有 GlobalPreprocessor |
| 订阅管理器 | `src/common/L4_0_engines/cognitive/perception/subscription.py` | 现有订阅管理 |
| 认知矩阵装配 | `configs/model/cognitive/cognitive_matrix_assembly.yaml` | 脑区组件装配配置 |

### B. 参考文档

- [全脑认知意识模型架构规范](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)
- [配置驱动架构规范](./CONFIG_DRIVEN_ARCHITECTURE.md)

---

**文档结束**
