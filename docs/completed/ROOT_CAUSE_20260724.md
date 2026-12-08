# 全脑模型根因分析与统一注册表架构方案

> 文档编号: ROOT_CAUSE_20260724
> 日期: 2026-07-24
> 状态: 根因已定位，架构方案已确定

---

## 一、问题全景

| 指标 | 数值 | 问题程度 |
|------|------|----------|
| call_specs 配置模块 | 56 个 | — |
| 方法匹配成功 | 8/56 (14%) | 🔴 严重 |
| 模块无法解析 | 43/56 (77%) | 🔴 严重 |
| 方法缺失 | 5 个 | 🟡 中等 |
| 可训练参数 | 1,084.9M | — |
| loss_compute 模块数 | 5 个(全aux_only) | 🔴 严重不足 |
| 实际收梯度的参数 | < 5M (仅jepa等小模块) | 🔴 严重 |

---

## 二、根因一：三套命名体系互不连通

### 2.1 三套命名体系

整个系统存在三套独立的模块命名/注册体系，它们之间没有一致性约束：

| 命名体系 | 定义位置 | 用途 | 示例 |
|----------|----------|------|------|
| **配置概念名** | `configs/wiring/call_specs.yaml` | 定义模块调用规格 | `thalamus`, `hippocampus`, `deep_transformer` |
| **系统属性名** | `configs/layers/layer6_runtime/_system_mount.yaml` | 决定 TiandaoSystem 上的属性 | `cognitive_system`, `knowledge_graph`, `hilbert_space` |
| **扩展注册名** | `configs/wiring/wiring_rules.yaml` → `_extension_modules` 字典 | bootstrap 工厂动态注册 | `thalamus`, `spiking_cnn`, `jepa_encoder`... |

### 2.2 断裂链路

```
call_specs 说 "thalamus"
    ↓
module_name_map 说 "去找 system.thalamus"
    ↓
_resolve_by_path 执行 getattr(system, 'thalamus')
    ↓
但 _system_mount.yaml 根本没创建 system.thalamus 属性
    ↓
thalamus 实际在 orch._extension_modules["thalamus"] 里
    ↓
但 _resolve_by_path 不支持 _extension_modules 路径
    ↓
❌ 返回 None
```

### 2.3 五层叠加缺陷

| 层级 | 缺陷 | 位置 |
|------|------|------|
| 缺陷1 | module_name_map.yaml 40条映射中36条路径错误 | `configs/wiring/module_name_map.yaml` |
| 缺陷2 | 脑区模块不在 system 对象上，在 _extension_modules 字典里 | `tiandao_system.py` vs `bootstrap.py` |
| 缺陷3 | _resolve_module_raw 传入 effective_key 而非 module_key | `runtime_orchestrator.py` L105 |
| 缺陷4 | _resolve_by_path 不支持 _extension_modules 路径 | `runtime_orchestrator.py` L234-267 |
| 缺陷5 | 硬编码别名表只覆盖9个模块，且部分指向不存在的属性 | `runtime_orchestrator.py` L146-182 |

### 2.4 本质

**不是"映射不够"的问题，而是系统缺少一个统一的模块注册表。** 配置层、系统层、解析层各说各话，没有单一事实来源（single source of truth）。

---

## 三、根因二：损失图三处断裂

### 3.1 断点A — loss_compute 阶段语义错配

`call_specs.yaml` 中 `call_site: loss_compute` 的5个模块**全部是 aux_only 辅助模块**，不产生可训练loss：

| 模块 | 做的事 | 产生可训练loss？ |
|------|--------|-----------------|
| dopamine.compute_rpe | 算奖励预测误差 | ❌ 副作用 |
| godel_agent.decide_and_update | 做决策 | ❌ 副作用 |
| self_state_fingerprinter.compute | 算指纹 | ❌ 统计量 |
| completeness_boundary.check | 边界检查 | ❌ 判断 |
| touch_encoder.__call__ | 触觉编码 | 模块无法解析 |

### 3.2 断点B — lm_loss 是死值

`build_state` 把 `lm_loss` 初始化为 `torch.tensor(0.0)`，整个 call_specs.yaml 中没有任何 `output_key: lm_loss`，lm_loss 永远是 0.0。

### 3.3 断点C — 认知→语言链路被 @torch.no_grad 切断

```
deep_hidden (有梯度)
    → cognitive_to_language (Linear, 有梯度)
    → lm_head (Linear, 有梯度)
    → respond_from_cognitive_state (@torch.no_grad)
    → 🔴 梯度在此被切断
```

SelfAssemblingModel 的 forward() 本可产生 logits 走交叉熵，但 call_specs 把它配在 `aux_post` 调 `respond_from_cognitive_state`（@torch.no_grad），而非在 loss_compute 调 forward。

### 3.4 结果

1084.9M 参数中 >1000M 收不到梯度。当前训练只在更新 jepa_encoder 等几个百万级小模块。

---

## 四、统一模块注册表架构方案

### 4.1 设计原则

**单一来源 + 统一提取 + 统一分配**

```
┌──────────────────────────────────────────────────────┐
│               统一模块注册表 (ModuleRegistry)          │
│                                                      │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │ _extension_ │  │ system 直接  │  │ orch 直接   │  │
│  │ modules字典 │  │ 属性(mount)  │  │ 属性        │  │
│  └──────┬──────┘  └──────┬───────┘  └──────┬──────┘  │
│         │                │                  │         │
│         └────────────────┼──────────────────┘         │
│                          ↓                            │
│              ┌───────────────────────┐                │
│              │  统一索引 (name→module) │                │
│              │  + 别名表 (alias→name)  │                │
│              │  + 元信息 (type/trainable) │             │
│              └───────────┬───────────┘                │
│                          ↓                            │
│              ┌───────────────────────┐                │
│              │  统一分配接口           │                │
│              │  resolve(name)         │                │
│              │  list_all()            │                │
│              │  stats()               │                │
│              └───────────────────────┘                │
└──────────────────────────────────────────────────────┘
```

### 4.2 核心设计

1. **单一来源**：bootstrap 注册时自动写入注册表，不再需要手动维护 module_name_map.yaml
2. **统一提取**：注册表自动扫描 _extension_modules + system属性 + orch属性
3. **统一分配**：RuntimeCallOrchestrator 从注册表获取模块，删除自己的8层解析逻辑

### 4.3 与现有架构的关系

| 现有机制 | 统一注册表后 |
|----------|-------------|
| module_name_map.yaml (手动维护40条) | 自动生成，不再需要手动维护 |
| _resolve_module_raw (8层回退) | 替换为 registry.resolve(name) |
| _resolve_by_path (仅system/orch) | 注册表直接索引，不再需要路径解析 |
| 硬编码别名表 (9条) | 注册表内置别名管理 |
| effective_key vs module_key Bug | 注册表同时索引两者 |

---

## 五、损失图修复方案

| 断点 | 修复方向 |
|------|----------|
| 断点A | 在 loss_compute 阶段调用 SelfAssemblingModel.forward，产生 logits → CE loss → 写回 lm_loss |
| 断点B | forward_core 的 deep_hidden 作为 SAM 输入，走 forward → lm_head → CE loss |
| 断点C | 训练路径移除 @torch.no_grad，梯度从 lm_head → cognitive_to_language → deep_transformer 贯通 |

---

## 六、实施计划与进展

### Phase 1: 统一注册表 (P0) — ✅ 已完成

#### 实现内容

1. **ModuleRegistry 类** (`src/common/L2_0_tools/connectors/module_registry.py`)
   - 递归收集 `_extension_modules`（从 orch → self_evol_orch → system 等子对象递归遍历）
   - 收集 system 直接属性（`_system_mount.yaml` 创建的属性）
   - 收集 orch 直接属性和嵌套编排器属性
   - 内置别名映射（17条，解决配置概念名与实际注册名的差异）
   - 统一查找接口 `resolve(name)`，同时索引模块名和别名
   - 元信息记录（来源、类型、参数量、可训练性）
   - 统计与诊断接口（`stats()`, `check_coverage()`）

2. **RuntimeCallOrchestrator 改造** (`src/common/L2_0_tools/connectors/runtime_orchestrator.py`)
   - `_resolve_module_raw` 从8层回退简化为 `registry.resolve(name)` + 兜底
   - 修复 `effective_key` vs `module_key` Bug：健康检查同时尝试两者
   - 删除 `_resolve_by_path` 的依赖（注册表直接索引）

3. **验证结果**

| 指标 | 旧方案 | 新方案 | 提升 |
|------|--------|--------|------|
| 模块解析率 | 13/56 (23%) | 36/56 (64%) | **+178%** |
| 方法匹配数 | 8/56 (14%) | 20/56 (56%) | **+300%** |
| 注册表模块数 | — | 46 个 + 17 别名 | — |
| 可见参数量 | 725M | 1,413M | +95% |

#### 剩余20个缺失模块分析

| 类别 | 数量 | 模块 | 原因 |
|------|------|------|------|
| skip_init factory 未执行 | 4 | deep_transformer, self_state_fingerprinter, completeness_boundary, env_curiosity_learner | factory 方法注册到 bt._extension_modules，但 bt 不在 _ModuleResolver 的递归路径上 |
| 真正不存在 | 6 | dual_memory, feedback_learning_system, gaba_network, working_memory, dream_time_model, field_energy | wiring_rules 中有定义但实例化失败或不存在的模块 |
| 示例模块 | 2 | example_module, decorated_module | 测试用模块，可忽略 |
| system 属性 | 1 | brainstorm_engine | _system_mount 创建但 system 对象上未找到 |
| 其它 | 7 | config_integrator, fusion_weight, godel_agent, self_organizing, serotonin_stabilizer, tts_voice_adapter, web_fetcher | 注册在 bootstrap 直接属性上，递归收集未覆盖 |

### Phase 2: 损失图贯通 (P0) — 待执行

### Phase 3: 多模态接入 (P1) — 待执行
1. 听觉/触觉编码器输出接入训练循环
2. 多模态联合损失真正生效
