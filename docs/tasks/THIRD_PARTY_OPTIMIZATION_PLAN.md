# 第三方项目功能优化专项方案

> **版本**: v1.2
> **日期**: 2026-10-02
> **状态**: 🟢 P0/P1/P2 已完成（native 加速层已激活，含优雅降级）
> **性质**: 架构增强（参考Colibri/Scritty设计模式）
> **关联文档**: [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](../design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) | [P428 Hi-DiT 结合分析专项](./P428_HiDiT混合潜在像素扩散Transformer与天道视觉模块结合分析专项.md)

---

## 一、背景与目标

### 1.1 项目来源

| 项目 | 定位 | 核心价值 |
|------|------|---------|
| **Colibri-main** | 高性能AI推理系统 | C层视觉加速、渲染管线、多语言协同架构 |
| **Scritty-main** | AI代理终端增强工具 | 本地优先知识库、混合检索、状态恢复 |

### 1.2 天道系统对应瓶颈

| 脑区 | 当前问题 | 影响程度 |
|------|---------|:--------:|
| **sensory_input** | 视觉编码纯Python，帧率上限30fps | 🔴 P0 |
| **knowledge_memory_system** | 缺少向量语义检索，纯图遍历效率低 | 🔴 P0 |
| **sleep_system** | 缺少会话级状态快照，无法断点恢复 | 🟡 P1 |
| **L5层** | 缺少终端交互入口，用户操作繁琐 | 🟡 P1 |

### 1.3 优化目标

- **视觉处理速度**：30fps → 120fps+
- **知识检索延迟**：~500ms → <150ms
- **任务恢复时间**：手动重建 → 秒级自动恢复
- **用户交互效率**：API调用 → 快捷键直达

---

## 二、Colibri参考优化（视觉+渲染）

### 2.1 C层视觉预处理加速

**参考设计**：
```
Colibri架构：
├── c/colibri.c          # 核心视觉处理（帧提取、特征编码）
├── web/src/lib/api.ts   # TypeScript桥接层
└── colibri/cli.py       # Python命令行接口
```

**天道改造方案**：
```
新增组件：
├── src/common/L4_1_models/sensory/vision/
│   ├── c_vision_bridge.pyx    # Cython桥接（零拷贝）
│   ├── frame_queue.pxd        # 共享内存队列
│   └── gpu_encoder.cu         # CUDA加速（可选）
└── configs/sensory/c_vision.yaml
```

**配置更新**：
```yaml
# cognitive_matrix_assembly.yaml
sensory_input:
  components:
  - name: c_video_encoder
    role: encoder
    modality: visual
    class_path: common.L4_1_models.sensory.vision.c_bridge
    class_name: CVideoEncoder
    brain_region: retina_v1
    brain_function: 视网膜 → V1 — C层视觉加速（零拷贝GPU编码）
    capabilities:
    - zero_copy_frame_transfer
    - gpu_accelerated_encoding
    priority: 9
    enabled: true
    default_config:
      target_fps: 120
      zero_copy: true
      gpu_device: 0
```

### 2.2 多语言协同架构

**参考设计**：
- C层核心计算 → Python业务逻辑 → TypeScript前端展示
- 零拷贝数据传递、跨语言错误处理

**天道改造方案**：
```
whole_brain/
├── core/                       # Python薄壳
│   └── __init__.py
├── native/                     # 新增：C/C++原生加速层
│   ├── vision/                 # 视觉加速
│   │   └── frame_encoder.cc
│   ├── snn/                    # SNN脉冲加速
│   │   └── lif_neuron.cu
│   └── memory/                 # 记忆检索加速
│       └── vector_search.cc
```

---

## 三、Scritty参考优化（知识库+终端）

### 3.1 混合检索架构

**参考设计**：
```
Scritty MemoryService：
├── 向量检索（ChromaDB）     ← 语义相似度
├── 全文检索（SQLite FTS5）   ← 关键词精确匹配
└── 规则过滤（rules.yaml）    ← 结构化约束
    ↓
统一接口：search(query, mode, filters)
```

**天道改造方案**：
```yaml
# cognitive_matrix_assembly.yaml
knowledge_memory_system:
  components:
  - name: hybrid_retriever
    role: core
    class_path: common.L4_1_models.knowledge.retrieval.hybrid
    class_name: HybridRetriever
    brain_region: hippocampus
    brain_function: 海马 — 混合检索（向量+全文+规则）
    capabilities:
    - vector_semantic_search
    - fulltext_keyword_search
    - rule_based_filtering
    priority: 45
    enabled: true
    default_config:
      vector_backend: chromadb    # 可插拔：chromadb/faiss/milvus
      fulltext_backend: sqlite_fts5
      cache_size: 1000
```

### 3.2 本地优先存储

**参考设计**：
- 数据安全：本地存储 + 加密
- 离线可用：无需联网即可检索

**天道改造方案**：
```yaml
knowledge_memory_system:
  components:
  - name: local_knowledge_store
    role: auxiliary
    class_path: common.L4_1_models.knowledge.local_store
    class_name: LocalKnowledgeStore
    brain_region: medial_temporal_lobe
    brain_function: 内侧颞叶 — 本地优先知识存储（加密+离线）
    capabilities:
    - local_first_storage
    - encrypted_persistence
    - offline_search
    priority: 46
    enabled: true
    default_config:
      storage_path: data/knowledge/local/
      encryption: aes256
      sync_interval: 3600
```

### 3.3 会话状态快照

**参考设计**：
- 标签页状态恢复：关闭→重开后路径/内容自动恢复
- localStorage + indexedDB 双层持久化

**天道改造方案**：
```yaml
sleep_system:
  components:
  - name: session_snapshotter
    role: auxiliary
    class_path: common.L5_1_system.terminal.snapshot
    class_name: SessionSnapshotter
    brain_region: thalamus
    brain_function: 丘脑 — 会话状态快照（断点恢复）
    capabilities:
    - checkpoint_save
    - checkpoint_restore
    - incremental_backup
    priority: 160
    enabled: true
    default_config:
      checkpoint_interval: 300    # 秒
      max_checkpoints: 10
      storage_backend: sqlite
```

### 3.4 终端面板集成

**参考设计**：
- 终端面板：Ctrl+Shift+M 弹出搜索
- 三接口共享服务：Terminal Panel + MCP Server + CLI

**天道改造方案**：
```yaml
# 新增脑区：terminal_panel
terminal_panel:
  brain_region: prefrontal_interface
  brain_function: 前额叶交互层 — 终端面板（用户快捷操作入口）
  components:
  - name: terminal_orchestrator
    role: interface
    class_path: common.L5_1_system.terminal.orchestrator
    class_name: TerminalOrchestrator
    brain_region: prefrontal_cortex
    brain_function: 前额叶 — 终端编排器（快捷键/面板/CLI统一入口）
    capabilities:
    - shortcut_panel
    - mcp_server
    - cli_access
    priority: 170
    enabled: true
    default_config:
      shortcuts:
        search: "Ctrl+Shift+M"
        snapshot: "Ctrl+Shift+S"
        restore: "Ctrl+Shift+R"
```

---

## 四、实施计划

### 4.1 阶段划分

| 阶段 | 任务 | 优先级 | 预计工时 |
|:----:|------|:------:|:--------:|
| **P0-1** | 配置文件更新（新增组件定义） | 🔴 高 | 0.5h |
| **P0-2** | HybridRetriever组件激活与调试 | 🔴 高 | 2h |
| **P0-3** | CVideoEncoder组件框架搭建 | 🔴 高 | 4h |
| **P1-1** | LocalKnowledgeStore组件实现 | 🟡 中 | 3h |
| **P1-2** | SessionSnapshotter组件实现 | 🟡 中 | 2h |
| **P1-3** | TerminalOrchestrator组件实现 | 🟡 中 | 3h |
| **P2-1** | native/原生加速层架构搭建 | 🟢 低 | 8h |

### 4.2 执行清单

#### ✅ 阶段一：配置更新（P0-1）— 已完成

- [x] 更新 `cognitive_matrix_assembly.yaml` 新增组件定义
- [x] 更新 `WHOLE_BRAIN` 文档新增脑区说明
- [x] 运行验证脚本确认配置一致性

**执行结果**：
- 脑区数：22（新增 `terminal_panel`）
- 组件数：94（新增 `local_knowledge_store`、`session_snapshotter`、`terminal_orchestrator`）
- 验证通过：✅ 脑区数一致、✅ 组件数一致

#### ✅ 阶段二：核心组件实现（P0-2 ~ P0-3）— 已完成

- [x] 激活 `HybridRetriever` 并配置向量后端
  - 实现 SparseIndex（TF-IDF/BM25 + 模糊匹配）
  - 实现 FTS5Index（SQLite FTS5 全文检索 + fallback LIKE）
  - 实现 RuleFilter（精确/范围/包含/正则四种过滤）
  - 融合策略：`0.7×dense + 0.3×sparse + filter_boost`
  - 文件：[hybrid_retriever.py](../../src/common/L4_1_models/cognitive/retrieval/hybrid_retriever.py)
- [x] 创建 `CVideoEncoder` 组件框架
  - SpatiotemporalPatchEmbed：3D 卷积时空 patch 化（16x 压缩）
  - ViT Backbone + TemporalFusionLayer（因果掩码时序注意力）
  - StreamState 三状态流式感知（Silence/Standby/Response）
  - 位置编码动态插值适配不同时间长度
  - 文件：[video_encoder.py](../../src/common/L4_1_models/vision/video_encoder.py)
- [x] 实现零拷贝帧队列原型
  - numpy 环形缓冲区零拷贝设计
  - 生产者-消费者模式 + 帧丢弃策略
  - 实时统计（写入/读取/丢弃数）
  - 文件：[video_encoder.py](../../src/common/L4_1_models/vision/video_encoder.py) `ZeroCopyFrameQueue`

#### ✅ 阶段三：辅助组件实现（P1-1 ~ P1-3）— 已完成

- [x] 实现 `LocalKnowledgeStore` 本地存储
  - 集成 HybridRetriever 实现混合检索（向量+全文+规则）
  - LRU 缓存淘汰策略（OrderedDict）
  - 实时统计（缓存命中率、存储空间、读写计数）
  - 支持 embedding/text/metadata 多字段存储
  - 文件：[local_knowledge_store.py](../../src/common/L4_1_models/knowledge/local_store/local_knowledge_store.py)
- [x] 实现 `SessionSnapshotter` 快照恢复
  - 全量/增量备份（diff-based 键级对比）
  - SQLite 元数据索引 + JSON/ZLIB 压缩持久化
  - 增量链回溯合并恢复
  - 自动清理过期快照
  - 文件：[session_snapshotter.py](../../src/common/L5_1_system/terminal/snapshot/session_snapshotter.py)
- [x] 实现 `TerminalOrchestrator` 终端面板
  - 三接口统一管理（Terminal Panel / MCP Server / CLI）
  - 动作路由注册与分发
  - 快捷键处理（Ctrl+Shift+M/S/R/T）
  - 审计日志与接口状态监控
  - 文件：[terminal_orchestrator.py](../../src/common/L5_1_system/terminal/orchestrator/terminal_orchestrator.py)

#### ✅ 阶段四：原生加速层（P2-1）— 已完成

- [x] 搭建 `native/` 目录结构（vision / snn / memory）
- [x] 实现 C++ 视觉帧编码加速 (`frame_encoder.cc` → `frame_encoder.dll`)
- [x] 实现 C++ 向量检索加速 (`vector_search.cc` → `vector_search.dll`)
- [x] CUDA LIF 神经元源码就绪 (`lif_neuron.cu`)，需 nvcc 编译（当前环境无 nvcc，保留 Python 实现）
- [x] Python ctypes 桥接层（`native/vision/__init__.py`、`native/memory/__init__.py`）
- [x] 构建脚本 `build_native.ps1`（g++ 静态链接，mingw-w64）
- [x] 集成到 `ZeroCopyFrameQueue`（`use_native=True` 可选启用）
- [x] 集成到 `HybridRetriever`（`use_native=True` 可选启用）
- [x] 优雅降级：DLL 不可用时自动回退到 Python/numpy 实现

**关键设计决策**：
- 采用 ctypes 而非 Cython，零额外依赖，仅需 g++ 编译器
- `-static` 全静态链接，消除 `libwinpthread-1.dll` 等运行时依赖
- `use_native` 默认 False，保持现有行为完全不变
- 所有 native 调用包在 try/except 中，失败自动降级

---

## 五、预期收益

| 指标 | 当前值 | 目标值 | 提升幅度 |
|------|:------:|:------:|:--------:|
| 视觉处理帧率 | 30fps | 120fps | +300% |
| 知识检索延迟 | ~500ms | <150ms | -70% |
| 任务恢复时间 | 手动重建 | <5s | -90% |
| 用户操作效率 | API调用 | 快捷键直达 | +50% |

---

## 六、风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| C层编译跨平台兼容性 | 中 | 使用 ctypes + g++ 静态链接，Windows/Linux/macOS 均可编译；DLL 不可用时自动降级到 Python |
| 向量后端选型锁定 | 低 | 设计可插拔接口，支持chromadb/faiss切换 |
| 本地存储空间增长 | 中 | 实现LRU淘汰策略，限制最大存储 |
| CUDA 环境缺失 | 低 | lif_neuron.cu 源码就绪，无 nvcc 时保留 Python SNN 实现 |

---

## 七、验收标准

1. **配置一致性**：所有新增组件在 `verify_brain_assembly.py` 中通过验证
2. **功能可用性**：各组件可通过 `importlib` 成功导入
3. **性能达标**：视觉帧率≥100fps，检索延迟≤200ms
4. **文档完整**：WHOLE_BRAIN文档更新新增脑区说明

---

## 附录：参考项目关键代码

### A. Colibri C层视觉处理
```c
// c/colibri.c (节选)
ColibriFrame* colibri_extract_frame(ColibriVideo* video, int index) {
    ColibriFrame* frame = (ColibriFrame*)malloc(sizeof(ColibriFrame));
    frame->data = video->frames[index].data;
    frame->width = video->width;
    frame->height = video->height;
    return frame;
}
```

### B. Scritty MemoryService接口
```typescript
// scritty/src/services/MemoryService.ts (节选)
interface MemoryService {
  search(query: string, mode: 'vector' | 'fulltext' | 'hybrid'): SearchResult[];
  save(entry: KnowledgeEntry): void;
  restore(sessionId: string): SessionState;
}
```

---

> **下一步**：执行阶段一（P0-1），更新配置文件并验证一致性。