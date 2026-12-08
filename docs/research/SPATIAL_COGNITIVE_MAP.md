# 空间认知地图 × 天道 — 架构整合

## 1. 论文核心框架

**Spatial Intelligence from a Cognitive Map Perspective** (Tian, Ji, Zheng et al., 2026)
中国科学院自动化研究所 · 多模态人工智能系统全国重点实验室

### 认知地图三要素

| 属性 | 定义 | 天道实现 |
|------|------|------|
| **Abstraction** (抽象性) | 原始感知 → 结构化实体/属性/关系/拓扑 | SpatialCognitiveMap.MetricLayer + RelationalLayer |
| **Globality** (全局性) | 局部观测 → 跨视角一致空间布局 | PCA对齐 + 协方差特征分解 |
| **Persistency** (持久性) | 记忆维护更新，不从头重建 | 指数衰减记忆 + 持久对象追踪 |

### 三种表示范式

| 范式 | 论文分类 | 天道对应 |
|------|------|------|
| **Metric** | 显式几何 + 参数化坐标 | SpatialGrid (空间哈希网格) |
| **Relational** | 结构化图 + 序列化图 | SceneKnowledgeGraph + KnowledgeGraph |
| **Hybrid** | 分层架构 + 特征融合 | SpatiotemporalCognitiveAxis (时间+空间+情景) |

### 三进程生命周期

```
Construction (感知→构建) → Inference (推理) → Realization (生成)
      ↓                                              ↓
  metric/relational/hybrid           static_synthesis/dynamic_simulation
```

## 2. 天道空间模块全景

```
configs/modules/ 中已注册的空间相关模块 (~30个)

视觉感知层:
  VisionEncoder / UnifiedVisionSystem      ← 图像→视觉嵌入
  VisualToCognitiveBridge                  ← YOLO检测→脉冲编码→认知矩阵
  FlowCognitiveBridge                      ← 光流→空间网格→认知矩阵

空间表示层:
  SpatialGrid (spatial_axis.py)           ← 哈希网格+语义嵌入+邻域注意力
  SpatialGrid增强版 (spatiotemporal_axis) ← 带时序衰减+线程安全
  SpatiotemporalCognitiveAxis             ← 时间+空间+情景记忆三轴

3D感知层:
  SLAMEngine                              ← ORB特征+光流追踪+位姿估计
  PointCloudProcessor                     ← 体素下采样+ICP配准+聚类分割
  MeshReconstructor                       ← Poisson/MarchingCubes重建

知识表示层:
  KnowledgeGraph                          ← 节点+边+来源分层
  SceneKnowledgeGraph                     ← 10种空间关系类型
  KGSelfBuilder                           ← SQLite自构建+增量更新

世界模型层 (7+ 实现):
  WorldModel / UnifiedWorldModel / SimplifiedWorldModel
  LecunWorldModel (JEPA) / ClosedLoopWorldModel / PDEWorldModel

因果推理层 (3个独立实现):
  CausalDiscoveryEngine  ← Granger因果+干预
  CausalInference        ← networkx图+相关性
  CausalReasoning        ← 世界模型因果组件
```

## 3. 新增五模块

| 模块 | 文件 | 行 | 功能 |
|------|------|:--:|------|
| **SpatialCognitiveMap** | [spatial_cognitive_map.py](../src/common/pipelines/spatial_cognitive_map.py) | 250 | 核心认知地图: Metric+Relational双层, Abstraction/Globality/Persistency三属性 |
| **SpatialPerceptionBridge** | [spatial_perception.py](../src/common/pipelines/spatial_perception.py) | 230 | 感知→构建: 视觉/SLAM/LiDAR多模态→抽象实体→网格映射→关系发现 |
| **SpatialReasoningBridge** | [spatial_reasoning.py](../src/common/pipelines/spatial_reasoning.py) | 270 | 推理: Embedding匹配/Prompt生成/API查询 三种范式 |
| **SpatialGenerationBridge** | [spatial_generation.py](../src/common/pipelines/spatial_generation.py) | 210 | 生成: 静态场景合成/动态世界模拟/3D重建/地图检索 |
| **SpatialOrchestrator** | [spatial_orchestrator.py](../src/common/pipelines/spatial_orchestrator.py) | 220 | 统一编排: 一键full_bind + cycle闭环 + run_loop |

### 3.1 核心地图类

```python
from tiandao.pipelines import SpatialCognitiveMap

cm = SpatialCognitiveMap(cell_size=1.0, grid_dim=32)

# Abstraction: 传感器→实体
state = cm.abstract_observation([
    {"object_id": "table_1", "label": "table", "position": (1.0, 2.0, 0.0),
     "bbox": (0.5, 1.5, 1.5, 2.5)},
    {"object_id": "chair_1", "label": "chair", "position": (1.2, 1.5, 0.0)},
])

# Globality: 多视角对齐
cm.integrate_global([view1, view2, view3])

# Persistency: 记忆存储
cm.persist(state, region_name="living_room")

# 查询: 空间 + 关系
spatial = cm.query_spatial(1.0, 2.0, radius=2)
rel = cm.query_relational("table_1")

# 三种输出范式
emb = cm.to_embedding("full")      # Map-as-Embedding  (128维)
txt = cm.to_prompt(max_entities=10)  # Map-as-Prompt    (自然语言)
api = cm.to_api_state()           # Map-as-API        (Dict快照)
```

### 3.2 统一编排闭环

```python
from tiandao.pipelines import create_spatial_orchestrator

orch = create_spatial_orchestrator(system)  # 一键绑定

for image, detections in camera_stream:
    cycle = orch.cycle(
        image=image, detections=detections,
        query_location=(x, y),
        query_text="这个区域有什么？",
        simulate_world=True, steps=5,
    )
    # cycle.map_entities        → 当前实体数
    # cycle.spatial_consistency → 空间一致性
    # cycle.generation          → 世界预测轨迹
```

## 4. 设计哲学共鸣

### 4.1 从碎片化到统一框架

论文指出空间智能研究长期分散在异构任务和模型范式中。天道系统同样面临30+空间模块分散在 cognitive/models/world_model/core/ 等多个目录的问题。

`SpatialCognitiveMap` 作为统一的表示蓝图，将所有空间模块通过 `bind_tiandao()` 编织为可互操作的认知地图，从"各自为政"走向"统一表示"。

### 4.2 从静态地图到动态记忆

论文强调 Persistency：地图应在记忆中维护更新，而非每次从零重建。天道系统通过：
- `SpatialCognitiveMap._memorized_regions` — 区域持久化
- `SpatialCognitiveMap._persistent_objects` — 物体跨帧追踪
- 指数衰减函数 `get_memory_decay()` — 模拟生物记忆衰减

### 4.3 从感知到认知到生成

论文的三进程 (Construction→Inference→Realization) 与天道"感知→认知→行动"的闭环高度吻合：

```
论文         天道
Construction → SpatialPerceptionBridge (天网)
Inference    → SpatialReasoningBridge (认知矩阵+因果+世界模型)
Realization  → SpatialGenerationBridge (天工+扩散生成)
```

## 5. 与 NeuroFlow 的协同

| 维度 | NeuroFlow | Spatial Cognitive Map | 协同效果 |
|------|-----------|----------------------|------|
| 统一表示 | zₙ (神经潜在) | Metric+Relational双层 | 神经↔空间 双向编码 |
| 可逆流 | XFM t∈[0,1] | Globality对齐 | 空间多视角一致性 |
| 概率性 | μ,σ² → 采样 | 记忆衰减+置信度 | 拥抱认知不确定性 |
| 可解释 | 流轨迹可视化 | to_prompt/to_api | 白盒空间推理 |

可通过 `NeuroTianwang` + `SpatialCognitiveMap` 联合使用：

```python
neuro_state = orch_neuro.tianwang.perceive(image)
spatial_state = orch_spatial.map.abstract_observation(observations)

# NeuroVAE的z_neuro 编码 空间地图的global_embedding
z_vis = spatial_state.get_full_state_vector()
z_neuro = neuro_state.z_neuro

# XFM可逆流：视觉空间 ↔ 神经表征
aligned = orch_neuro.align.align(z_vis, z_neuro)
```

## 6. 验证状态

| 测试 | 结果 |
|------|:--:|
| 6/6 空间认知地图集成 | ✅ |
| 791/791 系统集成验证 | ✅ |
| 42/42 端到端审计 | ✅ |
| 5/5 NeuroFlow | ✅ |
| 6/6 NeuroFlow 四人桥 | ✅ |

## 7. 相关文件

| 文件 | 用途 |
|------|------|
| [spatial_cognitive_map.py](../src/common/pipelines/spatial_cognitive_map.py) | 核心认知地图 |
| [spatial_perception.py](../src/common/pipelines/spatial_perception.py) | 感知桥 |
| [spatial_reasoning.py](../src/common/pipelines/spatial_reasoning.py) | 推理桥 |
| [spatial_generation.py](../src/common/pipelines/spatial_generation.py) | 生成桥 |
| [spatial_orchestrator.py](../src/common/pipelines/spatial_orchestrator.py) | 统一编排 |
| [test_spatial_cognitive_map.py](../scripts/test_spatial_cognitive_map.py) | 集成测试 |
