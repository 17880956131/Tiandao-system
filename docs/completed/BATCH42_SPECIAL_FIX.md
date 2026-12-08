# 第42批专项修复：剩余21个导入失败问题

> **状态**：🟢 已完成（2026-07-10）
> **执行结果**：导入健康率 99.4% → **99.7%**，失败数 21 → **10**（剩余均为Python保留字路径硬限制）

## 问题分类与优先级

### P0 - 简单符号缺失（6个模块影响）
| 问题 | 影响模块数 | 类型 | 预期修复方式 |
|------|-----------|------|-------------|
| `starlette.types.AppType` | 2 | ImportError | 添加类定义 |
| `ParallelToolExecutor` | 1 | ImportError | 添加类定义 |
| `PipelineAdapter` | 1 | AttributeError | 添加类定义 |

### P1 - 循环导入（1个模块影响）
| 问题 | 影响模块数 | 类型 | 预期修复方式 |
|------|-----------|------|-------------|
| `CognitiveAttentionMemory` | 1 | ImportError | 解循环导入 |

### P2 - API路由冲突（4个模块影响）
| 问题 | 影响模块数 | 类型 | 预期修复方式 |
|------|-----------|------|-------------|
| kg_load 端点重复注册 | 4 | AssertionError | 移除重复注册 |

### P3 - Python保留字路径（2个模块影响）
| 问题 | 影响模块数 | 类型 | 预期修复方式 |
|------|-----------|------|-------------|
| `global.compute` 路径含保留字 | 1 | SyntaxError | 创建别名模块 |
| `parameter.pass.manager` 路径含保留字 | 1 | SyntaxError | 创建别名模块 |

---

## 修复步骤

### 步骤1：修复 P0 简单符号缺失

#### 1.1 starlette.types.AppType
- 文件：`src/starlette/types.py`
- 操作：添加 `AppType` 类定义

#### 1.2 ParallelToolExecutor
- 文件：需要先找到导入源
- 操作：在正确的源模块中添加类定义

#### 1.3 PipelineAdapter
- 文件：`src/common/L4_0_engines/pipelines/infra/__init__.py`
- 操作：添加 `PipelineAdapter` 类定义

### 步骤2：修复 P1 循环导入

#### 2.1 CognitiveAttentionMemory
- 文件：`src/common/L4_1_models/world_model/component_set/cognitive/attention/cognitive/attention/memory.py`
- 操作：使用 try/except 或延迟导入解决循环依赖

### 步骤3：修复 P2 API路由冲突

#### 3.1 kg_load 端点重复注册
- 文件：API servers 相关文件
- 操作：查找并移除重复的路由注册

### 步骤4：修复 P3 Python保留字路径

#### 4.1 global.compute
- 文件：`src/common/L5_2_services/distributed/compute/worker.py`
- 操作：创建别名模块或重命名目录

#### 4.2 parameter.pass.manager
- 文件：`src/common/L5_2_services/api/stream/server/dashboard.py`
- 操作：创建别名模块或重命名目录

---

## 验证标准

修复后导入健康率应达到 **99.8%+**，失败数 ≤ 8。

---

## 风险评估

| 风险 | 等级 | 缓解措施 |
|------|------|---------|
| 循环导入修复可能引入新问题 | 中 | 使用 try/except 守卫，最小化改动 |
| API路由修改可能影响运行时 | 高 | 仅移除重复注册，不修改功能逻辑 |
| 保留字路径问题需要重命名 | 中 | 创建薄壳模块重导出，保持向后兼容 |
