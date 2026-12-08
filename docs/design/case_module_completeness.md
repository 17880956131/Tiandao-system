# 全脑认知意识模型模块完整性专项文档

## 1. 问题概述

系统启动时进行模块动态激活检查，发现 46 个注册模块中仅有 22 个成功激活，24 个模块激活失败。失败原因包括：
- 类导入错误（缺少 import 语句）
- 依赖缺失（缺少第三方包）
- 类注册失败（静默捕获错误，注册为 object）
- 模块名不匹配（配置名与实际注册名不一致）
- 接线规则未执行（bootstrap 规则未完全生效）
- 占位模块（示例模块未实现）

## 2. 失败模块分类

### 2.1 类别 A：类导入错误（代码错误）

| 模块 | 源文件 | 错误信息 | 修复难度 |
|------|--------|---------|---------|
| snn_processor | src/common/L3_0_base/models_snn/snn_processor.py | `name 'Optional' is not defined` | 简单 |

### 2.2 类别 B：类注册失败（注册为 object）

| 模块 | 源文件 | 状态 | 修复难度 |
|------|--------|------|---------|
| spiking_cnn | src/common/L4_1_models/snn/architectures/spiking_cnn.py | 注册为 object | 中等 |
| spiking_rnn | 存在 | 注册为 object | 中等 |
| snn_encoder | 存在 | 注册为 object | 中等 |
| liquid_coordination_engine | 存在 | 注册为 object | 中等 |
| unified_vla_model | 存在 | 注册为 object | 中等 |
| state_fingerprinter | 存在 | 注册为 object | 中等 |
| reflection_engine | src/common/L3_0_base/models_cognitive/reflection_engine.py | 注册为 object | 中等 |

### 2.3 类别 C：模块名不匹配

| 配置名 | 实际名 | 源文件 | 修复难度 |
|--------|--------|--------|---------|
| moe_router | cognitive_moe_router | 存在 | 简单 |
| feedback_learning | feedback_learning_system | 存在 | 简单 |
| self_state_fingerprinter | state_fingerprinter | 存在 | 简单 |

### 2.4 类别 D：接线规则未执行

| 模块 | 源文件 | 配置文件 | 修复难度 |
|------|--------|---------|---------|
| fusion_weight | src/common/L4_1_models/core/fusion_weight.py | wiring_rules.yaml | 简单 |
| align_fc | src/common/L4_1_models/core/align_fc.py | wiring_rules.yaml | 简单 |

### 2.5 类别 E：依赖缺失

| 模块 | 缺失依赖 | 修复难度 |
|------|---------|---------|
| recursive_consciousness_core | xxhash | 简单 |

### 2.6 类别 F：源代码缺失

| 模块 | 状态 | 修复难度 |
|------|------|---------|
| env_sensor | ❌ 无源代码 | 中等 |
| reflection_signature | ❌ 无源代码 | 中等 |
| self_organizing | ❌ 无源代码 | 中等 |
| example_module | 占位模块 | 低 |
| decorated_module | 占位模块 | 低 |

## 3. 修复策略

### 3.1 优先修复（高优先级）

1. **snn_processor.py**：添加 `from typing import Optional`
2. **模块名不匹配**：在 call_specs.yaml 中修正模块名映射
3. **fusion_weight/align_fc**：确保 wiring_rules.yaml 规则正确执行

### 3.2 中等优先级

1. **spiking_cnn/spiking_rnn**：修复类注册问题
2. **反射引擎**：修复 reflection_engine 注册
3. **缺失模块**：创建 env_sensor 等核心模块的最小实现

### 3.3 低优先级

1. **占位模块**：example_module、decorated_module 保持占位状态

## 4. 修复步骤

### 步骤 1：修复 snn_processor.py

```python
# 添加缺失的 import
from typing import Optional
```

### 步骤 2：修复模块名映射

在 call_specs.yaml 中将：
- `moe_router` → `cognitive_moe_router`
- `feedback_learning` → `feedback_learning_system`
- `self_state_fingerprinter` → `state_fingerprinter`

### 步骤 3：确保 wiring_rules.yaml 规则执行

检查 bootstrap_spiking_cnn、bootstrap_snn_processor 等规则的执行状态

### 步骤 4：创建缺失模块的最小实现

为 env_sensor、reflection_signature、self_organizing 创建最小可用实现

## 5. 验证标准

- 模块激活成功率 ≥ 90%（41/46）
- 无"模块不存在"错误
- 无"方法不可调用"错误
- 所有核心脑区模块（thalamus、hippocampus、cerebellum、basal_ganglia、amygdala）可用

## 6. 相关文件清单

- src/common/L3_0_base/models_snn/snn_processor.py
- src/common/L4_1_models/snn/architectures/spiking_cnn.py
- src/common/L4_1_models/core/fusion_weight.py
- src/common/L4_1_models/core/align_fc.py
- src/common/L3_0_base/models_cognitive/reflection_engine.py
- configs/wiring/call_specs.yaml
- configs/wiring/wiring_rules.yaml

---

## 7. 流量消耗分析与优化

### 7.1 问题概述

系统运行时网络流量消耗严重，主要表现为训练过程中频繁发起联网查询，导致带宽占用过高。

### 7.2 流量消耗来源分析

| 序号 | 来源模块 | 调用位置 | 默认频率 | 流量类型 | 严重程度 |
|------|---------|---------|---------|---------|---------|
| 1 | web_fetcher (RealWebFetcher) | call_specs.yaml 配置 | 每5步1次 | DuckDuckGo + Wikipedia API | 高 |
| 2 | web_fetcher (RealWebFetcher) | trainer.py 硬编码 | 无频率限制（满足条件即触发） | DuckDuckGo + Wikipedia API | 高 |
| 3 | EnvironmentalCuriosityLearner | environment_learner.py | 每2步主动探索1次 | 间接调用 web_fetcher | 中 |
| 4 | KG ondemand (OwnThink API) | on_demand.py | 查询即触发，无频率限制 | OwnThink API | 中 |
| 5 | WebLearningEngine | learn/orchestrator/core.py | 学习时触发 | 间接调用 web_fetcher | 低 |

### 7.3 根因分析

1. **双重调用叠加**：call_specs.yaml 配置的调用 + trainer.py 硬编码调用同时生效，导致实际查询频率远超预期
2. **缺少缓存机制**：相同或相似的查询词重复发起网络请求，没有本地缓存
3. **频率阈值过低**：novelty_score > 0.5 或 exploration_drive > 0.2 即触发，阈值过低导致频繁触发
4. **主动探索过于激进**：环境好奇心学习器默认启用主动探索，每2步就触发一次探索
5. **冷却时间不足**：相同实体的查询冷却时间仅5秒，几乎没有冷却效果

### 7.4 优化方案

#### 优化1：降低配置驱动的调用频率

- **文件**：`configs/model/wiring/call_specs.yaml`
- **修改**：web_fetcher 的 `interval` 从 `5` 调整为 `30`
- **效果**：配置驱动的查询频率降低 83%

#### 优化2：硬编码调用增加频率限制 + 去重保护

- **文件**：`src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`
- **修改**：
  - 新增 `_last_web_search_step` 记录上次查询步数
  - 新增 `_web_search_interval = 20`，每20步最多触发1次
  - 触发阈值从 `novelty_score > 0.5 or exploration_drive > 0.2` 提高到 `novelty_score > 0.6 or exploration_drive > 0.3`
  - 增加 `_runtime_orch.was_executed('web_fetcher')` 检查，避免与配置驱动调用重复
- **效果**：消除重复调用，硬编码查询频率降低约 70%+

#### 优化3：web_fetcher 增加缓存 + 频率限制

- **文件**：`src/common/L3_0_base/models_cognitive/web_fetcher/real.py`
- **修改**：
  - 新增查询结果缓存（TTL 3600秒，最大200条）
  - 新增频率限制（每分钟最多10次）
  - 空结果也缓存，避免重复查询无效关键词
  - `get_statistics()` 增加 cache_hits、cache_size、cache_hit_rate 统计
- **效果**：重复查询完全走缓存，理论上可减少 50%-90% 的实际网络请求

#### 优化4：环境好奇心学习器降频

- **文件**：`src/common/L4_0_engines/cognitive/curiosity/environment_learner.py`
- **修改**：
  - `min_novelty` 从 0.15 提高到 0.3
  - `query_cooldown` 从 5.0 秒提高到 60.0 秒
  - `active_exploration` 从 True 改为 False（默认关闭主动探索）
  - `explore_interval` 从 2 步提高到 50 步
- **效果**：主动探索基本停止，仅高新颖度触发查询

#### 优化5：KG ondemand 增加频率限制 + 空结果缓存

- **文件**：`src/common/L2_0_tools/knowledge/graph/kg/on/demand.py`
- **修改**：
  - 新增频率限制（每分钟最多20次）
  - 查询失败的实体也缓存空结果，避免重复查询
- **效果**：防止 KG 查询导致的流量突增

### 7.5 优化效果预估

| 指标 | 优化前 | 优化后（预估） | 降低比例 |
|------|--------|--------------|---------|
| 配置驱动查询频率 | 1次/5步 | 1次/30步 | ~83% |
| 硬编码查询频率 | 无限制 | 1次/20步 | ~90%+ |
| 重复查询比例 | 约30%-60% | ~0%（缓存命中） | 100% |
| 主动探索触发 | 每2步1次 | 默认关闭 | ~100% |
| 综合流量消耗 | 100% | 约10%-20% | 约80%-90% |

### 7.6 验证方法

1. 启动系统，运行训练100步
2. 查看 `RealWebFetcher.get_statistics()` 输出：
   - `total_searches` - 总查询次数（含缓存命中）
   - `cache_hits` - 缓存命中次数
   - `cache_hit_rate` - 缓存命中率
   - `success_rate` - 实际网络请求成功率
3. 监控实际网络流量，对比优化前后

### 7.7 相关文件清单

- `configs/model/wiring/call_specs.yaml` - web_fetcher 调用频率配置
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py` - 训练循环 web_fetcher 调用
- `src/common/L3_0_base/models_cognitive/web_fetcher/real.py` - RealWebFetcher 缓存与限流
- `src/common/L4_0_engines/cognitive/curiosity/environment_learner.py` - 环境好奇心学习器
- `src/common/L2_0_tools/knowledge/graph/kg/on/demand.py` - KG ondemand 频率限制
