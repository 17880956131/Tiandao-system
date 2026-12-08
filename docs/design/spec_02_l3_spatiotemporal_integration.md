# 专项二：L3 时空认知轴基类整合方案

> **创建日期**: 2026-07-12
> **范围**: L3_0_base/models_cognitive 层两套 SpatialGrid / TimeAxis 实现
> **目标**: 评估两套实现的整合价值与可行性，确定最优方案
> **风险等级**: 低（两套实现功能独立，整合主要是架构层面统一）

---

## 一、现状分析

### 1.1 两套实现概览

| 维度 | 旧版（认知轴架构） | 新版（时空认知轴） |
|------|-------------------|-------------------|
| **文件** | `spatial/axis.py` + `time/axis.py` | `spatial/spatiotemporal_axis.py` |
| **继承体系** | 继承 `BaseCognitiveAxis` / `BaseCognitiveAxisManager` | 独立实现，`SpatiotemporalCognitiveAxis` 继承 `BaseModule` |
| **管理器模式** | 有 Manager 类（工厂模式） | 无 Manager，直接使用 |
| **时空统一** | 空间、时间分属两个文件 | 统一在一个文件中，含统一入口类 |
| **线程安全** | 无锁 | 有 `threading.RLock()` |
| **预测缓存** | 无 | 有（prediction_cache + attention_cache） |
| **维度对齐** | 无固定维度 | state_dim=256, embed_dim=64 |
| **情景记忆** | 无 | 有 `EpisodicMemory` 类 |
| **引用方** | 1 处（L4 spatial/orchestrator） | 3 处（L4 historical, episodic_memory, flow） |

### 1.2 功能对比

#### TimeAxis 对比

| 功能 | 旧版 (`time/axis.py`) | 新版 (`spatiotemporal_axis.py`) |
|------|----------------------|--------------------------------|
| 循环缓冲 | ✅ deque | ✅ deque + TimeSlot 类型 |
| 推送状态 | ✅ push(state) | ✅ push(state, label, metadata) |
| 加权历史 | ✅ get_weighted_history | ✅ get_weighted_history（零填充安全） |
| 预测 | ✅ predict_next（4步加权趋势） | ✅ predict（差分+衰减，带缓存） |
| 回溯 | ✅ recall(time_index) | ✅ get_slot(tick) |
| 时间范围 | ✅ get_time_range | ✅ get_range |
| 模式分析 | ✅ analyze_patterns | ❌ 无（改为统计方法） |
| 时间事件检测 | ✅ get_time_events | ❌ 无 |
| 当前时间 | ✅ get_current_time() | ✅ current_tick (property) |
| 缓冲区大小 | ✅ get_buffer_size() | ✅ buffer_len (property) |
| 重置 | ✅ reset() | ❌ 无 |
| 状态统计 | ✅ get_status() | ✅ get_stats()（更详细） |
| **新增功能** | — | ✅ advance() / set_tick() 独立 tick 控制 |
| | — | ✅ prediction_error() 预测误差 |
| | — | ✅ temporal_change_rate() 时序变化率 |
| | — | ✅ 维度对齐（pad_or_truncate） |
| | — | ✅ 线程安全锁 |
| | — | ✅ 预测缓存 |

#### SpatialGrid 对比

| 功能 | 旧版 (`spatial/axis.py`) | 新版 (`spatiotemporal_axis.py`) |
|------|-------------------------|--------------------------------|
| 网格存储 | ✅ dict 语义嵌入 | ✅ dict 语义嵌入 + 访问计数 |
| 物体管理 | ✅ add/remove/get_objects_in_area | ⚠️ 仅通过 set_cell 的 object_id 设置 |
| 空间注意力 | ✅ spatial_attention（距离反比加权） | ✅ spatial_attention（指数衰减+缓存） |
| 模式分析 | ✅ analyze_patterns | ⚠️ spatial_entropy（替代方案） |
| 空间关系 | ✅ get_spatial_relations | ❌ 无 |
| 最近物体 | ✅ get_closest_objects | ❌ 无 |
| 状态查询 | ✅ get_status() | ✅ get_stats()（更详细，含热点单元） |
| 重置 | ✅ reset() | ❌ 无 |
| **新增功能** | — | ✅ 语义标签 + 语义搜索 |
| | — | ✅ 物体查找（按 ID 反查位置） |
| | — | ✅ apply_decay() 主动衰减 |
| | — | ✅ 注意力缓存 |
| | — | ✅ 维度对齐（pad_or_truncate） |
| | — | ✅ 线程安全锁 |

#### 新增：EpisodicMemory

新版独有功能，统一存储 (tick, location, state, summary) 四元组：
- 多维度检索：时间范围 / 空间范围 / 事件类型 / 能量阈值 / 关键词
- 事件类型索引（增量重建）
- 高能事件快速查询
- 与 SpatiotemporalCognitiveAxis 深度集成

---

## 二、问题分析

### 2.1 两套实现的关系

```
旧版（认知轴架构）          新版（时空认知轴）
┌──────────────────┐      ┌──────────────────────┐
│ BaseCognitiveAxis│      │ SpatiotemporalCogAxis │  ← 统一入口
│  └─ analyze_patt │      │  ├─ TimeAxis          │  ← 增强版
│                  │      │  ├─ SpatialGrid       │  ← 增强版
│ SpatialGrid      │      │  └─ EpisodicMemory    │  ← 新增
│ TimeAxis         │      │                      │
│ + Manager 模式   │      │ + 直接使用            │
└──────────────────┘      └──────────────────────┘
        ↑ 1 处引用                  ↑ 3 处引用
```

**核心判断**：两套实现是**同一概念的不同迭代版本**，而非不同域的不同概念。新版是旧版的功能增强 + 架构升级。

### 2.2 主要差异根源

| 差异点 | 原因 |
|--------|------|
| 继承体系不同 | 旧版遵循认知轴统一架构（BaseCognitiveAxis），新版走独立演进路线 |
| 线程安全 | 新版考虑了并发场景，旧版假设单线程 |
| 时空统一 | 新版将时间+空间+记忆整合为统一系统，旧版是分离的 |
| 功能侧重 | 旧版偏"模式分析"（analyze_patterns），新版偏"预测+记忆" |
| Manager 模式 | 旧版支持多实例管理，新版默认单实例组合 |

### 2.3 引用影响评估

| 实现 | 引用方数量 | 引用方 |
|------|-----------|--------|
| 旧版（cognitive axis） | 1 | `L4/pipelines/spatial/orchestrator.py` |
| 新版（spatiotemporal） | 3 | `L4/cognitive/historical/time/axis.py`<br>`L4/cognitive/episodic_memory.py`<br>`L4/cognitive/integrations/variants/flow.py` |

新版引用方更多，且在持续演进（有 EpisodicMemory 等新功能）。

---

## 三、整合方案评估

### 方案 A：新版完全替代旧版（推荐）

**做法**：
1. 旧版 `SpatialGrid` / `TimeAxis` 改为从新版再导出（别名）
2. 旧版 Manager 类标记为 deprecated，引导迁移
3. 仅有的 1 处引用方修改为使用新版

**优点**：
- 消除重复，统一代码维护
- 新版功能更丰富（线程安全、缓存、情景记忆等）
- 引用方少（仅 1 处），迁移成本低

**缺点**：
- 旧版的 Manager 模式在新版中无直接对应
- 旧版的部分功能（get_spatial_relations、get_closest_objects、get_time_events）新版缺失

**迁移成本**: ⭐（低）

---

### 方案 B：旧版向新版对齐，保留双轨

**做法**：
1. 旧版继承新版或复用新版核心逻辑
2. 旧版 Manager 模式保留，但内部实现委托给新版
3. 补齐新版缺失的旧版功能（可选）

**优点**：
- 对外 API 完全兼容
- 内部实现统一，减少维护成本

**缺点**：
- 增加一层封装，略增复杂度
- 需要补齐新版缺失功能才能完全复用

**迁移成本**: ⭐⭐（中低）

---

### 方案 C：保持现状，明确分工

**做法**：
- 旧版 = 认知轴架构的一部分（遵循 BaseCognitiveAxis 接口）
- 新版 = 独立时空系统（功能更完整、独立演进）
- 在文档中明确两套的定位和适用场景

**优点**：
- 零迁移成本
- 两套各有定位，互不干扰

**缺点**：
- 功能高度重叠，维护成本翻倍
- 开发者困惑：应该用哪套？

**迁移成本**: ⭐（零成本，但技术债务保留）

---

## 四、推荐方案与实施计划

### 4.1 推荐：方案 A（新版完全替代旧版）+ 渐进迁移

**核心理由**：
1. 新版引用方更多（3 vs 1），是事实上的演进方向
2. 新版功能更完善（线程安全、缓存、情景记忆、维度对齐）
3. 旧版仅 1 处引用，迁移成本极低
4. 符合"单一真实来源"的架构原则

### 4.2 实施步骤

#### Phase 1：桥接层建立（零风险）
1. 旧版 `SpatialGrid` / `TimeAxis` 改为从新版再导出
2. 旧版 Manager 类保留，但内部委托给新版实例
3. 旧版独有功能（get_spatial_relations 等）作为扩展方法补充到新版
4. 所有测试通过，对外 API 不变

#### Phase 2：引用方迁移（低风险）
1. 唯一引用方 `spatial/orchestrator.py` 评估迁移可行性
2. 若新版功能满足需求，直接切换到新版 API
3. 若依赖 Manager 模式，保留旧版调用（桥接层已保证兼容）

#### Phase 3：旧版 deprecated 标记
1. 在旧版文件顶部添加 deprecated 注释
2. 引导新代码使用新版
3. 长期观察，确认无新引用后可考虑删除

### 4.3 风险控制

| 风险 | 缓解措施 |
|------|---------|
| 旧版 API 不兼容 | 桥接层保留旧版类名和方法签名 |
| 行为差异 | 补充单元测试，验证关键方法行为一致 |
| 性能影响 | 新版已有缓存优化，预期性能更好；实测验证 |
| 意外回归 | 完整 CI 验证，确保 3872/3891 健康率不降 |

---

## 五、待补充功能清单

旧版有、新版缺失的功能（整合时需补齐）：

### TimeAxis 缺失功能
| 功能 | 旧版方法 | 优先级 |
|------|---------|--------|
| 时间事件检测 | `get_time_events(threshold)` | P2（低，可用 prediction_error 替代思路） |
| 模式分析 | `_analyze_patterns_core` | P2（可用 temporal_change_rate 部分替代） |
| 重置 | `reset()` | P1（高，基础功能） |

### SpatialGrid 缺失功能
| 功能 | 旧版方法 | 优先级 |
|------|---------|--------|
| 空间关系（方向+距离） | `get_spatial_relations(x, y, radius)` | P2（低，可自行计算） |
| 最近物体排序 | `get_closest_objects(x, y, max_count)` | P2（低，可自行排序） |
| 模式分析 | `_analyze_patterns_core` | P2（可用 spatial_entropy 部分替代） |
| 重置 | `reset()` | P1（高，基础功能） |
| 物体独立管理 | add/remove/get_objects_in_area | P1（中，目前耦合在 set_cell 中） |

---

## 六、后续行动项

1. ✅ **现状分析完成** — 两套实现功能对比完成
2. ⏳ **验证引用方依赖** — 检查 `spatial/orchestrator.py` 具体使用了旧版哪些功能
3. ⏳ **确定整合方案** — 基于引用方实际需求确认方案
4. ⏳ **建立桥接层** — 旧版再导出新版，保证 API 兼容
5. ⏳ **补齐缺失功能** — 优先补齐 reset() 等 P1 功能
6. ⏳ **迁移引用方** — 逐步切换到新版 API
