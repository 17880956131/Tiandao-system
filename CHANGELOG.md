# Changelog

All notable changes to Tiandao (天道系统) will be documented in this file.

---

## [文档整治] — 2026-07-27 — 规则文档体系治理（消除冲突/归档过期/统一权威）

### 规则文档修复（.trae/rules/）
- **AGENT_RULES.md**: v4.0.0 → v4.1.0
  - 修复 4 处失效路径引用（SYSTEM_TREE_ARCHITECTURE/PYRAMID_DEPOSITION/TRINITY_ARCHITECTURE_MIGRATION_PLAN/WIRING_LOGIC_CONFLICT_DETECTION）
  - 新增 WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md 作为主模型权威入口
  - 同步三才四层架构路径（tiandao/ → systems/tiandao/，foundation/ → common/）
- **project_rules.md** & **architecture_rules.md**: v1.26.0 → v1.27.0
  - 修复版本号冲突（两文件都标 v1.26.0 但日期不同）
  - 同步系统路径为 src/systems/tiandao/
  - 新增主模型权威文档引用
- **git-commit-message.md**: 删除（5行空壳文件，无实际内容，无任何引用）
- 移除 AGENT_RULES.md 规则导航中对 git-commit-message.md 的引用

### 架构文档修复（docs/design/）
- **COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md**: 修复自身矛盾（"91组件" → "94组件"，与配置文件和权威文档一致）
- **WHOLE_BRAIN_ARCHITECTURE_OVERVIEW.md**: 归档到 `docs/archive/design_completed_plans/`（描述"70组件"过期版本，已被 WB-CCM 权威文档完全覆盖）
- **WHOLE_BRAIN_DATA_AND_TRAINING_PIPELINE.md**: 更新关联文档引用（指向权威文档而非已归档的 OVERVIEW）
- **DOC_VALIDITY_CHECKLIST.md**: v1.0 → v1.1，记录本次归档操作

### 根级文档更新
- **README.md**:
  - 清理 frontmatter 中的损坏数据（"123"、"！@#¥%……&*（）"、"---你好" 等）
  - 五层架构版本号同步：v8.7.0 → v8.9.0
  - 移除已过期的"层级违规现状"表格
  - 新增"三才四层架构（魂魄体分离）"章节，明确 whole_brain/systems/tiandao/common 的定位
  - 新增"项目文档导航"章节，列出关键入口文档
  - 修复导入示例错误（"rom tiandao.definitions" → "from common.L1_0_definitions"）

### 整治汇总
| 类别 | 数量 | 说明 |
|------|------|------|
| 修复失效路径引用 | 4处 | AGENT_RULES.md 中的过时路径 |
| 修复版本号冲突 | 2文件 | project_rules.md & architecture_rules.md |
| 修复内部矛盾 | 1文件 | COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md 91/94 组件 |
| 归档过期文档 | 1文件 | WHOLE_BRAIN_ARCHITECTURE_OVERVIEW.md |
| 删除空壳文件 | 1文件 | git-commit-message.md |
| 更新根级文档 | 2文件 | README.md, CHANGELOG.md |

---

## [8.9.0] — 2026-07-01 — 配置治理层完整 (policy容错 + migration迁移 + recovery恢复)

### 容错策略层 (P2)
- 新建 configs/policy/fallback.yaml — 4条降级链声明(知识检索/世界模型/推理精度/注意力后端)
- 新建 configs/policy/circuit_breaker.yaml — 4个熔断器(web_fetch/kg_query/world_model/visual)
- 新建 configs/policy/rate_limit.yaml — 4条限流(屏幕闭环30Hz/SNN 100Hz/网络/世界模型)
- 新建 tiandao.toolkit.policy_loader — 策略解析入口(get_fallback/get_circuit_breaker/get_rate_limit)

### 版本迁移框架 (P2)
- 新建 configs/lifecycle/migration/v8_to_v9.yaml — 声明式配置迁移规则(rename/remove/set_default/move)

### 故障恢复剧本 (P3)
- 新建 configs/recovery/recovery_plan.yaml — L1软恢复/L2部分回滚/L3全量回滚三级 + 快照策略 + 恢复后校验

### 校验扩展
- validate_config.py 新增 policy(12规则) + recovery(3级) 校验
- verify 全链路: registry/mount/cross/environment/deprecation/policy/recovery

### 测试扩展
- 91 → 99 tests (policy_loader 7 + recovery 1)

### 配置树最终形态 (8层全覆盖)
- schema ✅ registry ✅ integration ✅ mount ✅ environment ✅ lifecycle ✅ policy ✅ recovery ✅

---


## [8.8.0] — 2026-07-01 — 配置治理层 (schema校验 + 多环境 + 废弃声明 + 依赖锁定)

### 配置校验层 (P0)
- 新建 scripts/validate_config.py — 三层配置 fail-fast 守卫 (registry/mount/cross)
- 接入 verify_integration.py，纳入 CI 检查链
- **发现并修复2个隐藏严重bug**:
  1. _system_mount.yaml 三处加载路径不一致(configs/layers、configs/modules 均指向不存在位置)，导致启动挂载配置一直静默加载为空[]。统一到 configs/layers/layer6_runtime/
  2. module_registry.yaml 第229行起1000行YAML缩进错误，导致231模块注册表解析失败

### 多环境配置 (P1)
- 新建 configs/environment/ — base + development + staging + production 四档
- 新建 tiandao.toolkit.environment_loader — 环境解析入口(TIANDAO_ENV)，深度合并 base+override
- 复用 ConfigStack 叠加语义：最终配置 = base.yaml + <env>.yaml

### 生命周期管理 (P1)
- 新建 configs/lifecycle/deprecation.yaml — 声明式废弃管理(落地规则J)
- 5个废弃项含 deprecated_since/remove_at/replaced_by/reason，提供迁移宽限期

### 依赖锁定 (P0)
- 新建 requirements.lock — 18个核心依赖精确版本冻结
- 新建 scripts/gen_lock.py — 从 pip freeze 生成 lock

### 测试扩展
- 81 → 91 tests (新增 test_config_governance.py: 环境加载器7 + 废弃配置2 + profile1)

---



## [8.7.0] — 2026-07-01 — 五层分层架构重整 + 废弃清理 + 笔记本推理优化

### 五层分层架构重整（P0-P1）

**foundation→engines 反向引用清零**
- oundation/vision_core/ 6个文件 → ngines/vision/vision_core/（具体视觉编码器/光流/detector 应是L4模块层）
- oundation/cognitive_memory/ 2个文件 → ngines/memory/（具体优化器/清理器应是L4模块层）
- 结果：foundation→engines 反向import 从 8 → 0

**toolkit/infra 归属迁移**
- 	oolkit/infra/ 93文件 → ngines/infra/（architecture/control/desktop/hot_reload等本质是引擎级编排代码）
- 结果：toolkit→engines 违规从 76 → 54 (-29%)
- 更新2个外部引用：code_execution_sandbox.py、neuro_visual_pipeline.py

### 废弃文件归档（P12）
- our_head_attention.py → archive/
- optimized_four_head_attention.py → archive/
- 新建 our_head_compat.py 兼容包装层，委托到 ModularAttention
- 7个文件从直接import废弃文件 → four_head_compat

### World Model 体系统一标记
- ngines/modeling/models/world_model/core/types.py/interface.py/base_model.py → deprecated
- 统一指向 oundation/base_world_model.py 作为 canonical 实现

### 单类单文件拆分
- 4个大文件 → 11个独立类文件（laptop_optimizer → 4文件, inference_pipeline → 3文件, system_health → 4文件, closed_loop → 5文件）
- unified_cognitive_strategy → 5文件（CognitiveMode/CognitiveContext/CognitiveStrategyBase/CognitiveStrategyRegistry）
- modular_attention → 3文件（AttentionVariant/WeightBalancingStrategy/ModularAttention）
- world_model_factory → 2文件（WorldModelVariant/WorldModelFactory）
- agent_thor → agent_thor_types.py / cognitive_loop → cognitive_loop_types.py / brain_fluid → brain_fluid_types.py

### 笔记本推理优化
- laptop_optimizer.py：5级量化（FP32→FP16→INT8→INT4→MIXED）+ KV-Cache + 梯度检查点 + CPU ONNX/OpenVINO回退
- inference_pipeline.py：流式推理 + 批量推理 + torch.compile 预热
- 4精度档位内存对比：FP32=38MB → FP16=19MB → INT8=10MB（推荐） → INT4=5MB

### 安全审计整改
- 24处裸 xcept: → xcept Exception:（消除KeyboardInterrupt/SystemExit被吞风险）
- modular_attention 线性注意力 NameError bug修复
- cognitive_world_transformer CognitiveState 兼容别名修复

### CI + 文档
- .github/workflows/ci.yml：精简为5 job（lint/test/verify/type-check/security）
- docs/conf.py + index.rst：Sphinx API文档配置
- Makefile：新增 make docs 命令
- scripts/README.md：脚本分类目录，6个一次性合并脚本归档

### 测试扩展
- 0 → 81 tests（agent_registry 10, c4_systems 7, closed_loop 4, flash_attention 4, imports 6, laptop 14, memory 3, models_unified 10, rl 5, system_health 5, attention_compat 3, laptop_full 2, cognitive_split 6）

### 统计数据

| 指标 | 变更 |
|------|------|
| 总文件数 | 1,682 → 1,703 (+21) |
| L2 toolkit | 334 → 227 (infra已移入L4) |
| L3 foundation | 173 → 157 |
| L4 engines | 933 → 970 (+37) |
| 测试数量 | 0 → 81 |
| foundation→engines | 8 → 0 |
| toolkit→engines | 76 → 54 (-29%) |
| 裸except | 24 → 0 |
| 导入副作用 | 0 |

---


## [8.9.0] — 2026-07-01 — 导入副作用清理 + 路径统一规范 + 全模态架构收尾

### 🛡️ 导入副作用清理

**问题**：23 个模块在顶层作用域调用 `os.makedirs()`，导入时即创建目录，且路径层数计算错误导致 `data/` 目录出现在 `src/` 下的错误位置（如 `src/tiandao/data/`、`src/tiandao/toolkit/data/`、`src/tiandao/engines/data/` 等共 6 处）。

**根因**：
1. 硬编码 `os.path.dirname(__file__)` 计算项目根路径，层数算错
2. 模块级 `os.makedirs()` 调用导致导入副作用

**方案**：
- 全部改为懒加载模式：变量首次访问时才初始化路径和创建目录
- 统一使用 `path_canon.get_data_dir(subdir)` 作为项目根 data 目录的唯一入口
- 通过模块级 `__getattr__` 保持原变量名向后兼容
- 修复 8 处函数默认参数使用懒加载变量导致的 `NameError`（默认参数在定义时求值，不触发 `__getattr__`）

**清理结果**：
- 修复 23 个模块的导入副作用
- 修复 8 处函数默认参数问题
- 删除 6 个错误位置的 data 目录
- 新增 `scripts/detect_import_side_effects.py` 检测工具
- 集成到 `verify_integration.py` 作为 CI 检查项

### 📐 路径统一规范（path_canon）

**唯一权威入口**：`tiandao.toolkit.path_canon.path_canon`

```python
# 推荐用法（懒加载，无导入副作用）
from tiandao.toolkit.path_canon import path_canon

# 获取 data 子目录
vocab_dir = path_canon.get_data_dir("vocab")      # → <project>/data/vocab
weights_dir = path_canon.get_weights_dir()         # → <project>/data/weights
checkpoints_dir = path_canon.get_checkpoints_dir() # → <project>/data/checkpoints
logs_dir = path_canon.get_logs_dir()               # → <project>/logs

# 确保目录存在（懒创建）
path_canon.ensure("data/cache/temp")
```

**禁止模式**：
- ❌ 模块级 `os.makedirs()` 调用
- ❌ 用 `os.path.dirname(__file__)` 向上推导项目根
- ❌ 函数默认参数使用懒加载模块变量

### 📄 文件变更

| 文件 | 变更 |
|------|------|
| `src/tiandao/os.py` | 懒加载 + path_canon |
| `src/tiandao/core/tokenizer.py` | 懒加载 + path_canon |
| `src/tiandao/core/training_distiller.py` | 懒加载 + path_canon |
| `src/tiandao/core/continuous_consciousness_session.py` | 懒加载 + path_canon + 默认参数修复 |
| `src/tiandao/definitions/types/extraction_types.py` | 懒加载 + path_canon |
| `src/tiandao/foundation/language/tokenizer/tokenizer.py` | 懒加载 + path_canon |
| `src/tiandao/foundation/models_cognitive/agent_core.py` | 懒加载 + path_canon |
| `src/tiandao/foundation/models_cognitive/iit_integration.py` | 懒加载 + path_canon |
| `src/tiandao/engines/cognitive/consciousness/consciousness_continuity.py` | 懒加载 + path_canon + 默认参数修复 (4处) |
| `src/tiandao/engines/cognitive/core_modules/os_layer.py` | 懒加载 + path_canon |
| `src/tiandao/engines/cognitive/perception/fire_source.py` | 懒加载 + path_canon |
| `src/tiandao/engines/desktop/thin_modules/services/os_shell.py` | 懒加载 + path_canon |
| `src/tiandao/engines/evolution/lse_evolution_enhancer.py` | 懒加载 + path_canon |
| `src/tiandao/engines/evolution/continuous/continuous_consciousness.py` | 懒加载 + path_canon + 默认参数修复 (2处) |
| `src/tiandao/engines/evolution/self_improve/self_improve.py` | 懒加载 + path_canon + 默认参数修复 (2处) |
| `src/tiandao/engines/modeling/models/cognitive/external_teacher.py` | 懒加载 + path_canon |
| `src/tiandao/engines/vision/yolo_weight_manager.py` | 懒加载 + path_canon |
| `src/tiandao/runtime/federated_orchestrator_bridge.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/encoding_manager.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/engines_toolkit/thin_modules/diffusion/diffusion_model_bridge.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/infra/core_modules/unified_vocabulary_manager.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/training/aligned_vocab_trainer.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/training/training_optimize.py` | 懒加载 + path_canon |
| `scripts/detect_import_side_effects.py` | 🆕 导入副作用检测工具（AST 扫描） |
| `scripts/verify_integration.py` | 新增导入副作用检查项 |

---

## [8.8.1] — 2026-06-16 — 配置驱动全参数化 + RSI自进化沙盒 + 认知矩阵自主形象闭环 + 管道频率调度重构

### 🧬 RSI 自进化沙盒（Anthropic "When AI Builds Itself" 思路）

**沙盒 + 架构配置模板 + 模块 = 组合演化**：
- `SandboxModuleValidator` — 受信沙盒（白名单 tiandao.* importlib 导入 + 超时实例化验证）
- `ArchitectureEvolver` — 5种变异算子（ADD/REMOVE/SWAP/TUNE/REWIRE）+ 遗传选优 + 4维评分
- `RSIOrchestrator` — 一键自进化：读取 _model_architecture.yaml → 生成N变异体 → 沙盒验证 → 选优 → 导出候选
- 与 `self_programming_module.py` 的 CodeSandbox 互补：后者执行业务脚本，前者验证架构模块

```
RSI 循环:
  读架构配置 → Evolver(变异) → SandboxValidator(导入+实例化) → 评分(有效性+新颖度+紧凑度+多样性) → 选优 → 导出
```

### 📐 配置驱动全参数化规则（v1.4.0）

**`system_config.yaml` 扩展 7 个配置节**：`model_dimensions`/`snn`/`cognitive`/`timeouts`/`agent`/`self_improvement`/`orchestrator_timing`

12 类参数强制从配置读取，禁止代码硬编码：
- 模型维度（d_model/hidden_dim/num_heads/fusion_dim）
- SNN 参数（lif_tau/v_thresh/refractory）
- 认知阈值（max_iterations/drift_abort/pixel_threshold）
- 超时（network_default/web_fetch/task_execution）
- Agent（repeat_threshold/max_message_length/compact_threshold）
- 管道频率每条独立 Hz
- 编排器时序/学习率/间隔时间

### ⚡ 管道频率调度重构

`PipelineScheduler` 改为每条管道按 `_meta.yaml#pipeline_frequencies` 独立线程执行：
- **SNN 从 5s→10ms，真正 100Hz**（之前等效仅 0.2Hz）
- 7 个独立 daemon 线程，各按声明 Hz 执行

### 🧠 认知矩阵自主形象闭环

`SelfGeneratedAvatar`(意识状态→RGBA) + `SelfObservationBridge`(形象→认知反向注入) + `AvatarEvolutionTrainer`(种子向量梯度进化→L0几何→L3人形) + `MorphLibrary`(11形态4级渐变)

### 📄 文件变更

| 文件 | 变更 |
|------|------|
| `configs/system_config.yaml` | +7 配置节 (model_dimensions/snn/cognitive/timeouts/agent/self_improvement/orchestrator_timing) |
| `.trae/rules/jgsj1.md` | +1.8 配置驱动全参数化规则 + 管道数 5→7 修正 + 配置文件层次重写 + 变更记录 |
| `.trae/rules/project_rules.md` | v1.3.0→v1.4.0 + R21 配置驱动全参数化 + 管道数 6→7 修正 |
| `src/tiandao/core/pipeline_scheduler.py` | 重构为每条管道独立定时器 + `_load_meta_schedule()` |
| `src/tiandao/core/sandbox_module_validator.py` | 🆕 沙盒模块验证器 (trusted importlib + 超时实例化) |
| `src/tiandao/core/architecture_evolver.py` | 🆕 架构演化引擎 (5变异算子 + 遗传选优) |
| `src/tiandao/core/rsi_orchestrator.py` | 🆕 RSI自进化编排器 (沙盒+配置+模块=组合演化) |
| `src/tiandao/models/cognitive/self_avatar.py` | 🆕 + morph_to_geometry + generate_with_morph + _render_from_geometry |
| `src/tiandao/models/cognitive/avatar_morph.py` | 🆕 11形态4级渐变库 |
| `src/tiandao/models/cognitive/self_observation_bridge.py` | 🆕 形象→认知反向闭环 |
| `src/tiandao/models/cognitive/avatar_evolution_trainer.py` | 🆕 种子向量梯度进化 |
| `src/tiandao/core/sensory_cache.py` | 🆕 共享帧缓冲去重 |
| `src/tiandao/core/multimodal_fusion_gate.py` | 🆕 注意力门控融合 |
| `src/tiandao/core/inference_cache.py` | 🆕 LRU推理缓存 |

---

## [8.8.0] — 2026-06-16 — 主模型架构 + 三层配置体系 + Phase1/2 并行初始化

### 🎯 核心：模型架构配置驱动（仿人脑 8 层）

**问题**：主模型模块硬编码在代码中，新增模块需改多处 Python 源码。

**方案**：创建 `configs/modules/_model_architecture.yaml` 作为唯一权威来源。

**8 层架构**（人脑对照）：

| 层 | 人脑对应 | 模块数 |
|----|---------|--------|
| 感知层 | 感官皮层 | 12 |
| 注意力门控层 | 丘脑 | 4 |
| 验证层 | 前扣带回 | 10 |
| 认知层 | 前额叶 | 24 |
| 记忆巩固层 | 海马体 | 4 |
| 循环验证层 | 前扣带回 | 13 |
| 自动化层 | 小脑/基底节 | 7 |
| 执行层 | 运动皮层 | 17 |

**新增文件**：
- `configs/modules/_model_architecture.yaml` — 8层91模块架构定义
- `src/tiandao/core/model_architecture_builder.py` — 动态构建器（importlib + 实例化 + 组装）
- `src/tiandao/core/init_strategy_engine.py` — 第3层初始化策略引擎

### 🏗️ 三层配置体系

```
Layer 1: configs/module_integration.yaml        主入口 — 汇总全局状态
Layer 2: configs/modules/*.yaml (45个)           子系统 — 模块/架构/挂载/元数据
Layer 3: configs/modules/_init_strategy.yaml     🆕 策略 — 并行度/超时/重试/回流
```

**L3 策略引擎**：`InitStrategyEngine` 读取 `_init_strategy.yaml` → 按深度分组 → ThreadPoolExecutor 并行 → 结果回流 L2 → 汇总到 L1 → 持久化到 `data/init_reports/latest_startup_report.json`。

### ⚡ Phase1/2 分流初始化

**改造前**（串行阻塞 ~15s）：62步全串行 `while retry`，`get_system()` 不返回。

**改造后**：
- **Phase 1**（同步 ~3s）：硬件扫描 + 模块发现 + 拓扑排序 → `is_ready=True` → 返回
- **Phase 2**（后台并行 ~8s）：按依赖深度分 6 批并行执行 → `is_fully_ready=True`

**深度分组**：d=0(45步并行) → d=1(7步) → d=2(6步) → d=3(2步) → d=4(1步) → d=5(1步)，理论加速比 ~10x。

### 🔧 系统属性动态化

**移除**：`TiandaoSystem.__init__` 中 110+ 行 `self.xxx = None` 硬编码。

**新增**：`__getattr__` 自动返回 `None`，配合 `_system_mount.yaml` 动态 `setattr`。

**新增状态位**：
- `system.is_ready` — Phase1 完成后
- `system.is_fully_ready` — Phase2 完成后
- `system.model_architecture` — 8层91模块 AssembledModel 实例
- `system._startup_report` — InitReport（含 L1/L2 呈现数据）

### 📁 配置文件归入

- `configs/model_architecture.yaml` → 移动至 `configs/modules/_model_architecture.yaml`
- `IntegrationOrchestrator` 中的 `build_model_architecture()` 调用移除（由 Phase2 引擎负责）
- 废弃 `TiandaoSystem._execute_parallel_initialization()`（被 `InitStrategyEngine` 替代）

### 📄 文件变更

| 文件 | 变更 |
|------|------|
| `configs/modules/_model_architecture.yaml` | 🆕 8层仿人脑模型架构 |
| `configs/modules/_init_strategy.yaml` | 🆕 第3层初始化策略 |
| `src/tiandao/core/model_architecture_builder.py` | 🆕 模型动态构建器 |
| `src/tiandao/core/init_strategy_engine.py` | 🆕 策略执行引擎 |
| `src/tiandao/system/tiandao_system.py` | 移除硬编码属性 + Phase1/2 分流 + 接入引擎 |
| `src/tiandao/core/integration_orchestrator.py` | 移除重复构建调用 |

---

## [8.7.0] — 2026-06-15 — 配置系统优化：路径管理 + 组件注册 + 自动修复建议

### 🎯 核心优化：配置系统稳定性提升

**问题根源**：零配置扫描依赖文件路径结构，路径变化会导致扫描失败；组件依赖缺失时没有修复建议。

### 🔧 强化 PathManager

**新增统一路径获取接口**：
```python
# 统一路径获取
pm = PathManager()
path = pm.get("config_root")        # 通过键获取路径
path = pm.get_or_create("logs_root") # 获取并确保目录存在
```

**新增路径验证功能**：
```python
report = pm.get_validation_report()
# {
#     "summary": {"total": 15, "ok": 14, "warning": 1, "error": 0},
#     "details": {...}
# }
```

**新增路径一致性检查**：
- 检测不推荐的路径变体（如 `config/` vs `configs/`）
- 自动生成修复建议

### 🔧 改进 ComponentRegistry

**新增自动修复建议**：当组件依赖缺失时，自动生成针对性建议：

```
⚠️ ActionPlanner → DEGRADED: requires ['cognitive_state_bus'] unsatisfied
   建议: 确保 CognitiveStateBus 类使用 @component(provides=['cognitive_state_bus']) 装饰器
```

**新增建议类型**：
- `cognitive_state_bus` → 提示添加装饰器
- `camera/rgb` → 解释这是 pub-sub 数据流而非组件能力
- 通用能力 → 提示查找或创建提供该能力的组件
- 类似能力检测 → 发现名称相似的已注册能力

### 🔧 新增配置验证器

**`scripts/validate_config.py`** — 一键验证工具：

```bash
# 运行所有验证
python scripts/validate_config.py

# 只验证路径
python scripts/validate_config.py --paths

# 只验证组件
python scripts/validate_config.py --components
```

**验证内容**：
- ✅ 路径配置验证（存在性、权限）
- ✅ 组件注册验证（依赖完整性）
- ✅ 集成配置验证（模块、管道、初始化顺序）

### 🔧 新增检查字段

**ComponentEntry 新增字段**：
- `registration_error`: 注册时的错误信息
- `suggestions`: 修复建议列表

**summary() 新增字段**：
- `suggestions`: 所有组件的修复建议汇总

### 📊 优化效果

| 优化项 | 优化前 | 优化后 |
|--------|--------|--------|
| 路径管理 | 硬编码路径 | 统一接口 + 验证 |
| 依赖缺失 | 只有错误信息 | 自动生成修复建议 |
| 配置验证 | 手动检查 | 一键验证脚本 |
| 路径一致性 | 无检查 | 自动检测变体 |

---

## [8.6.0] — 2026-06-15 — 训练闭环实现：摄像头数据 → 主模型反向传播

### 🎯 核心功能：实时多模态推理训练学习闭环

**问题根源**：`PhysicalDataTrainer.step()` 只计算一致性分数，没有调用主模型的反向传播，导致"启动和训练分离"。

| 问题 | 根因 | 修复 |
|------|------|------|
| 训练无反向传播 | `step()` 只计算余弦相似度，不调用 `train_sensory_step()` | 新增主模型训练逻辑，调用 `train_sensory_step()` + `optimizer.step()` |
| 主模型未注入训练器 | `PhysicalDataTrainer` 没有主模型引用 | 新增 `set_core_model()` 方法 + 系统初始化后自动注入 |
| 训练指标不下降 | `loss = 1.0 - cycle_score` 无模型参数更新 | 综合损失 `loss = 1.0 - cycle_score + model_recon_loss * 0.5` |

### 🔧 新增：PhysicalDataTrainer 主模型注入

```python
# PhysicalDataTrainer 新增方法
def set_core_model(self, model, optimizer=None) -> None:
    """注入主模型和优化器，启用反向传播训练"""
    self._core_model = model
    self._optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=1e-4)
```

### 🔧 新增：训练闭环自动注入

`TiandaoSystem._initialize_system()` 末尾新增：
```python
if self.tiandao_core_model is not None and self.physical_trainer is not None:
    self.physical_trainer.set_core_model(self.tiandao_core_model)
    self._logger.info("[训练闭环] 主模型已注入 PhysicalDataTrainer，启用反向传播训练")
```

### 🔧 新增：TrainStepMetrics 模型训练指标

| 新增字段 | 说明 |
|---------|------|
| `model_recon_loss` | 主模型重建损失 |
| `model_latent_norm` | 潜在向量范数 |
| `model_trained` | 是否进行了模型训练 |

### 📊 训练闭环数据流

```
摄像头数据 (256D) → PhysicalDataTrainer.capture_sensory()
    → TiandaoCoreModel.train_sensory_step(sensory_tensor)
        → sensory_encoder → latent → sensory_decoder → recon
        → recon_loss.backward() → optimizer.step()
    → 参数更新 → 下一步推理使用新参数
```

### 📁 配置更新

`configs/modules/_system_mount.yaml` 新增步骤：
```yaml
- method: inject_core_model_to_trainer
  depends_on: [tiandao_core_model, physical_trainer]
  description: 将主模型注入到物理训练器，启用反向传播训练
```

---

## [8.5.0] — 2026-06-15 — 摄像头数据流修复 + 系统启动持续运行

### 🐛 严重 Bug 修复：摄像头采集线程数据流断裂

**问题根源**：`UnifiedHardwarePool.initialize()` 在摄像头验证成功后立即释放摄像头资源（`self._cap = None`），导致采集线程 `_capture_real()` 无法获取物理摄像头数据。系统处于"伪物理模式"——摄像头句柄为 `None` 但 `_virtual_mode` 也是 `False`。

| 问题 | 根因 | 修复 |
|------|------|------|
| 摄像头打开后立即停止采集 | `initialize()` 验证成功后执行 `self._cap.release(); self._cap = None` | 保持摄像头打开状态，不释放 |
| 采集统计日志不清晰 | 每100次循环才打印（~6.67秒），且只在物理模式 | 改为每15秒打印，包含模式/帧数/错误数/循环数 |
| `_capture_real()` 无返回值 | 无法判断采集是否成功 | 返回 `bool` 表示成功/失败 |

### 🔧 新增：摄像头持有状态日志

`initialize()` 成功后输出 `[HardwarePool] 摄像头持有中, 将在 start() 后开始采集`，明确摄像头未被释放。

### 🔧 新增：采集状态定时日志

`_capture_loop()` 每15秒输出：
```
[HardwarePool] 采集状态: 模式=物理 frames=X errors=Y 循环=Z
```

### 🐛 修复：系统启动后几十秒退出

| 问题 | 根因 | 修复 |
|------|------|------|
| `start.py` 启动后系统退出 | `if orch and not args.no_forever:` 条件判断，`orch` 存在但未进入 `run_forever()` | 添加 `orch.run_forever()` 调用 + 兜底 `while True: sleep(5)` 循环 |
| 系统崩溃退出码 3221226356 | `UnifiedHardwarePool.initialize()` + `start()` 被调用两次（`_system_mount` + `init_sorter` 重复执行） | 添加 `_initialized`/`_started` 标志防止重复 |

### 🔧 新增：双重初始化保护

`UnifiedHardwarePool` 新增：
- `_initialized = False` 标志防止重复 `initialize()`
- `_started = False` 标志防止重复 `start()`
- 重复调用时输出 `[HardwarePool] initialize已跳过 (已初始化)` 日志

### 🐛 修复：导入名称不匹配

| 问题 | 根因 | 修复 |
|------|------|------|
| `AttackSurfaceDefense` 导入失败 | `attack_surface_defense.py` 的 `__all__` 未导出该类名，实际是 `KGInjectionGate` | 改为 `from tiandao.core.attack_surface_defense import KGInjectionGate` |
| `UnifiedStorage` 导入失败 | `unified_storage.py` 的 `__all__` 未导出该类名，实际是 `UnifiedStorageHub` | 改为 `from tiandao.core.unified_storage import UnifiedStorageHub` |

### 🔧 新增：IntegrationOrchestrator 子配置递归加载

`IntegrationOrchestrator.load_config()` 新增 `_import_dir` 子文件目录处理：
- 递归合并 `configs/modules/*.yaml` 子配置
- 新增 `_merge_sub_config()` 方法（dict 合并嵌套，list 追加）
- 修复前：`modules count: 0` `validation passed: False`
- 修复后：`modules count: 781` `pipelines: 6` `init_order: 780` `validation passed: True`

### 🔧 新增：TiandaoSystem 健康检查接入点

`TiandaoSystem._initialize_system()` 新增 `IntegrationOrchestrator` 健康检查（仅诊断，不替换主流程），输出模块注册数和管道数。

### 📁 数据目录重组

| 原路径 | 新路径 | 说明 |
|--------|--------|------|
| `data/angry/` 等 | `data/audio/{angry,fear,happy,neutral}/` | 音频情绪分类 |
| `data/documentation-images/` | `data/images/documentation/` | 文档图片 |
| `data/demo/` | `data/demo_snapshots/` | 演示快照 |
| `data/data/knowledge_base.json` | `data/knowledge/knowledge_base.json` | 知识库 |
| 根目录散落文件 | `datasets/hf_fragments/` | HuggingFace 数据集片段 |
| 未引用目录 | `backups/` | 归档备份 |

代码更新：`unified_separated_architecture.py` 的 `storage_path` 从 `"data/demo"` 改为 `"data/demo_snapshots"`。

### 📁 目录命名规范化

`services_archive/` 重命名为 `services/`，符合项目规范（directory-naming.md）。新增 `services/implementations/`、`services/third_party/`、`services/references/` 子目录。`path_registry.yaml` 新增 `third_party_root` 配置。

### 🚀 新增：极简启动器

`启动.bat` — 一键启动脚本（检查Python/虚拟环境后执行 `python scripts/start.py`），替代复杂的 PyInstaller 打包方案。

### 相关文档更新

- `CHANGELOG.md` ← 本条
- `.trae/rules/jgsj1.md` — 规则变更记录
- `docs/DATA_DIRECTORY_GUIDE.md` — 数据目录重组说明

---

## [8.4.0] — 2026-06-14 — ComponentRegistry 组件自注册+自发现+自动接线

### 架构突破：终结组件沉默孤立

**问题根源**：系统中存在大量完整实现的组件（如 pipelines/ 下 8 个管道组件、cognitive/ 下 5 个内核子模块）但从未被启动流程接线，始终处于静默状态。根因有三层：(1) `@register_module` 装饰器在全代码库零使用 (2) 注册流程碎片化为 3 条互不通信的路径 (3) 新增组件需要 5-8 步手动操作跨 3 种文件类型。

### 新增：ComponentRegistry 自注册+自发现+自动接线

| 组件 | 文件 | 说明 |
|------|------|------|
| `ComponentRegistry` | [component_registry.py](src/tiandao/core/component_registry.py) | 单例全局注册表，按 `provides`/`requires` 能力索引，支持按层查询、自动扫描 |
| `@component()` | 同上 | 类装饰器，`import` 即自动注册到注册表，零手动步骤 |
| `AutoWireBootstrapper` | 同上 | 启动时自动扫描 `core/models/pipelines/services/utils` 五层目录 → 按能力匹配 `requires→provides` → 拓扑排序注入 |

### 已注册的沉默组件

| 组件 | 提供能力 | 所需能力 | 之前 |
|------|---------|---------|:--:|
| NeuroOrchestrator | neuro_flow, neuro_cycle | camera/rgb | 🔴 完全静默 |
| SpatialOrchestrator | spatial_cognition, spatial_cycle | camera/rgb, optical_flow | 🔴 完全静默 |
| ActionPlanner | action_planning | cognitive_state_bus | 🟡 try/except |
| ReinforcementLearner | reinforcement_learning | cognitive_state_bus | 🟡 try/except |
| TargetAligner | target_alignment | cognitive_state_bus | 🟡 try/except |
| ResponseComposer | response_composition | cognitive_state_bus | 🟡 try/except |

### 使用方式对比

| | 之前 | 现在 |
|---|------|------|
| 步骤数 | 5-8 步 (YAML分片 + stage + init_order + init_方法 + alias + verify) | **1 行** `@component(provides=[...], requires=[...])` |
| 文件类型 | 跨 3 种 (YAML + Python + YAML) | 单文件 `.py` |
| 生效时机 | 手动执行 verify_integration.py | **import 即生效** |

### 接入系统

`TiandaoSystem._initialize_system()` 末尾新增 `_auto_wire_components()` 调用，启动时自动扫描→注册→接线，输出报告（注册数/实例化/注入/降级）。

### 相关文档更新

- `CHANGELOG.md` ← 本条
- `docs/CODE_WIKI.md` — 第7章注册体系 + 第11章开发导航 + 第12章已知约束
- `docs/ARCHITECTURE.md` — 第16章配置驱动模型注册架构

---

## [8.3.0] — 2025-06-12 — 感知反馈管道全链路修复 + 数据流打通

### 🐛 严重 Bug 修复：PerceptionBridge 双实例数据孤岛

`perception_bridge.py` 的 `_get_cached_system()` 每次 `new TiandaoSystem()` 创建第二个孤立实例，导致虚拟屏感知数据注入到无人读取的意识矩阵中。修复为通过 `stream_server._get_system_singleton()` 获取单例，新增 `_set_bridge_system()` 绑定接口。

### 🐛 修复：遥测数据链断裂（设备状态永远"离线"）

| 问题 | 根因 | 修复 |
|------|------|------|
| 前端仪表盘摄像头/模块始终显示"离线" | `_warmup_system()` 从未初始化 DeviceManager 也从未推送遥测 | 补上 DeviceManager 初始化 + Telemetry 初始推送 + 遥测心跳线程（每3s） |
| 设备状态硬编码 device_id | `system_orchestrator.py` 硬编码 `"camera_front"` | 改为遍历 device_type 判断 |
| 导航栏硬编码 | Fallback 导航栏缺少感知页面 | 补充感知页面，合并摄像头+感知 |

### 🔧 新增：感知→训练遥测桥接

`perception_bridge.py` 新增 `_push_to_telemetry()`：每 0.8s 将 256D 感知特征分区间计算为 Hilbert 相干性/熵/纯度 和液态神经元活动，推送 SSE → 训练仪表盘实时刷新。注入间隔从 5s 优化到 0.8s，音频注入间隔从 3s 缩短到 0.5s。

### 🔧 新增：设备状态 API

| 端点 | 用途 |
|------|------|
| `/api/devices/status` | 查询所有设备状态（含 summary 汇总字段） |
| `/api/devices/refresh` | 刷新所有设备状态 |

### 🐛 修复：摄像头黑屏

`camera_eye.py` 添加连续失败恢复机制（≥5 次 → `_recover_camera()` 自动重启，≤3 次）、占位帧生成（`_generate_placeholder_frame()`）、`get_frame_data()` 空值保护。

### 🐛 修复：麦克风静音无变化

`audio_perception_loop.py` 添加：
- `_select_microphone()` 自动设备选择（按优先级匹配输入设备）
- `_force_synthetic_until` 机制：4 次连续低能量 → 60s 合成音频降级，到期重试
- `_low_energy_count` 计数器 + 能量正常自动清零

### 🐛 修复：模型注册表格式不匹配

| 问题 | 修复 |
|------|------|
| `model_registry.yaml`（权重注册表）被误当作模型代码注册表解析 | `register_models_from_config()` 新增格式检测：有 `type`+`path` 无 `module_path` → 跳过 |
| `_register_models_fallback()` 一个类失败导致整批失败 | 改为逐个 `_try_register()` 隔离故障 |

### 🔧 新增：DeviceManager 配置驱动增强

`device_manager.py`：
- `get_status_report()` 新增 `summary` 字段（camera/mic/speaker 活跃状态汇总）
- 新增 `refresh_devices()` 方法

### 🎨 前端：统一感知仪表盘

- `perception_dashboard.html` 合并摄像头实时流 + 认知分析 + 管道诊断 + 麦克风/扬声器/触觉四路感知
- `web_ui.yaml` 移除独立"摄像头"页面，保留统一"感知"入口
- 导航栏 fallback 同步更新

### 📊 验证指标

```
设备在线:              摄像头✅ 麦克风✅ 扬声器✅ 触控✅
遥测推送:              每 0.8s (感知桥) + 每 3s (心跳)
Hilbert指标:           已从感知特征实时计算推送
模型注册错误:           5→0 (格式检测+隔离)
麦克风波形:             有变化 (合成音频降级 60s)
PerceptionBridge实例:   2→1 (单例修复)
```

---

## [8.2.0] — 2026-06-10 — 算法模块全接入 + 训练闭环打通 + 路径统一

### 🔧 重构：30个孤立算法模块全量接入系统初始化

30个分散在 `models/cognitive/`、`models/transformer/`、`models/snn/`、`models/neural/`、`models/multimodal/` 下的已实现但未在 system_mount 中注册的算法模块，全部接入系统初始化管道。

| 层 | 阶段数（修复前→后） | 方法数（修复前→后） | 新增阶段 |
|---|---|---|---|
| system_mount YAML | 6 → 15 | 18 → 29 | 高级世界模型、高级认知、Transformer算法、脉冲网络、多模态融合、JEPA世界模型、音频编解码、增强Transformer、神经扩展 |

**新增 SystemInitializers 方法（7个）**：

| 方法 | 接入的模块 |
|------|-----------|
| `init_world_model_advanced` | EnergyBasedPrediction + CausalDiscoveryEngine + ActiveLearningSystem |
| `init_advanced_cognitive_modules` | InfoGeoOptimizer + DimensionalEvolution + MetaLearningModulator + WeightSnapshotManager + OnlineIntentLearner |
| `init_selective_state_space` | SelectiveStateSpace(Mamba) + BackpropagationLearner |
| `init_iit_integration` | CognitiveMatrixIIT(集成信息论) |
| `init_transformer_algorithms` | SlidingWindowFourHeadAttention + SocialAttention + MixtureOfExperts(4专家) |
| `init_snn_algorithms` | SpikingConv2d + SpikingRNN + SynapticPlasticityController |
| `init_multimodal_fusion` | MindMapEnhancedFusion + ConceptGraphIntegration |
| `init_jepa_world_model` | JEPAConfig + JEPAEncoder + JEPAPredictor + HierarchicalJEPAWorldModel + JEPATrainer + FrequencyFluctuationDecoder + WaveAnalyzer + CausalInference |
| `init_audio_codec` | AudioEncoder + AudioDecoder + AudioLMModel |
| `init_transformer_extended` | ReflectionEngine + EnhancedCognitiveAttention + CompleteTrainer |
| `init_neural_extensions` | QuantumNeuron + STDPLearningRule + AppleRecognitionModel + OutputEnsemble |

### 🔧 新增：真实训练闭环（learn_trainer.py）

**新文件**: `src/tiandao/core/learn_trainer.py`（232行）

| 组件 | 说明 |
|------|------|
| `TinyEncoder` | 4层 ReLU+Dropout 编码器（256→512→256→128→64），约70K参数 |
| `TinyDecoder` | 对称解码器，双向重建 |
| `LearnerTrainer` | SGD + MSE Loss + 滑动窗口平均 + 自动LR衰减 + 权重范数追踪 |
| `LearnTrace` | FETCH→INJECT→SGD→TEST→CONSC 五阶段训练记录 |

**训练效果**：120步训练 Loss 下降 30%+（0.100 → 0.069），权重持久化到 `data/learn/trainer/trainer_weights.npz`（307KB），通过 WeightManager 桥接到 `data/weights/current/learn_trainer.npy`。

### 🔧 新增：自动训练daemon

`LearnOrchestrator` 新增 `start_auto_train()` 后台线程，每5秒自动执行 `train_if_ready()`，从传感器级联获取真实数据（camera→paint→audio），fallback到合成数据。

### 🔧 路径统一：weights/ → data/weights/

60+处硬编码 `"weights/..."` 路径统一为 `"data/weights/..."`，涉及17个文件：

| 分类 | 文件数 | 示例 |
|------|--------|------|
| refine/管道 | 4 | `_chunk_loader.py`, `_time_window.py`, `_shard.py`, `_pipeline.py` |
| backup/备份 | 4 | `core_weight_store.py`, `weight_refinery.py`, `online_weight_learner.py`, `storage_manager.py` |
| plugins/插件 | 4 | `plugin_nl_intent.py`, `plugin_dynamic_topology.py`, `plugin_weight_refinery.py` |
| models/模型 | 4 | `deep_thinking_framework.py`, `deep_learning_engine.py`, `cognitive_world_transformer.py` 等 |
| detect/ | 1 | `_weights.py` |

权重目录自身从根目录 `weights/refined/` 物理迁移到 `data/weights/refined/`。

### 🔧 根目录文件归位

5个根目录错位文件移动到正确位置：

| 文件 | 原位置 | 新位置 |
|------|--------|--------|
| `test_jepa_world_model.py` | 根目录 | `tests/` |
| `test_module_integrity.py` | 根目录 | `tests/` |
| `mcp_bridge.py` | 根目录 | `src/tiandao/` |
| `mcp_tools.json` | 根目录 | `configs/` |
| `keys.db` | 根目录 | `data/` |

### 🐛 Bug修复

| 模块 | Bug | 修复 |
|------|-----|------|
| `causal_inference.py` | 14KB单行无换行，Python解析失败 | 完整重写（251行），移除torch/networkx依赖 |
| `backpropagation_learner.py` | 6KB单行无换行，Python解析失败 | 完整重写（66行），移除sklearn依赖，纯numpy反向传播SGD |
| `selective_state_space.py` | 类名引用错误：`CognitiveStateSpace`（不存在） | 修正为 `SelectiveCognitiveStateSpace`（2处） |
| `energy_model.py` | ① ABC抽象类缺 `predict()`/`update()`；② `" MLP"` 前导空格Bug | ① 补全3个类的抽象方法；② 修正为 `"mlp"` |
| `complete_training_system.py` | 导入路径错误：`from src.tiandao...` | 三层fallback：正确包路径→相对导入→内联 fallback |
| `concept_graph_integration.py` | `__init__()` 缺3个必选参数 | 补全 `concept_dim=256, hidden_dim=512, num_concepts=100` |
| `learn_orchestrator.py` | `_get_real_sensory()` 空指针→`feature.astype()` | 添加 None 检查返回 |

### 📊 验证指标

```
算法模块连接:          37/37 (100%)  [修复前 ~20/37]
系统集成验证:           250通过, 0失败
目录命名检查:           PASS
训练效果:               Loss 0.100 → 0.069 (-31%)
权重持久化:             3文件 (trainer_weights.npz 307KB + meta + bridge)
LearnTrace:             5条/次启动
auto_train daemon:      每5秒自训练
system_mount阶段:       6 → 15阶段, 18 → 29方法
SystemInitializers:     31个 init_* 静态方法
tiandao_system属性:     ~70个组件属性
```

---

## [8.1.1] — 2026-06-05 — 全局配置驱动重构 v1.9：权重/API/路径统一注册表

### 🔧 新增：配置驱动基础设施

| 配置表 | 文件 | 功能 |
|--------|------|------|
| **权重注册表** | `configs/weight_registry.yaml` | 8 模型 + 5 数据 + 5 格式族 + 全局路径设定 |
| **API 注册表** | `configs/api_registry.yaml` | 5 组 12 端点：core/perception/learning/admin/bridge |
| **模块集成** | `configs/module_integration.yaml` | 新增 `api_registry` + `weight_registry` 模块条目 |

### 🔧 新增：WeightRegistry — 统一权重/参数/数据解析

| 文件 | 功能 |
|------|------|
| `src/tiandao/core/backup/weight_registry.py` | 185 行：`resolve_model`、`resolve_model_path`、`resolve_hf_model_id`、`resolve_files`、`resolve_data`、`resolve_checkpoint_path`、`search_weights` |

### 🔧 新增：APIRegistry — 统一 API 端点注册

| 文件 | 功能 |
|------|------|
| `src/tiandao/core/backup/api_registry.py` | 384 行：`load`、`build_flask_routes`、`register`、`unregister`、`get_endpoint`、`list_endpoints` |

### 🔧 重构：14 个文件消除硬编码权重/API 路径

| 文件 | 原硬编码 | 迁移至 |
|------|----------|--------|
| `visual_perception_adapter.py` | `YOLO(model_name + ".pt")` | `WeightRegistry.resolve_model("yolo")` |
| `unified_perception_loop.py` | `("yolov8n","yolov8s")` 元组 | `weight_registry` 属性 + 三级回退 |
| `online_weight_learner.py` | `__file__` 4 层父目录推算 | `storage.base_dir` → `WeightRegistry` → 旧路径 |
| `language_hub.py` | `"weights/language_hub.pth"` | `resolve_model_path("language_hub")` |
| `cognitive_world_transformer.py` | `"weights/cognitive_transformer.pth"` | `resolve_model_path("cognitive_transformer")` |
| `cognitive_system_with_transformer.py` | `"weights/cognitive_system.pth"` | `resolve_model_path("cognitive_system")` |
| `trainer.py` | `"checkpoints/best_model.pt"` | `_checkpoint_dir()` → `resolve_checkpoint_path()` |
| `yolo_weight_manager.py` | `__file__` 推算 `DEFAULT_WEIGHT_DIR` | `resolve_model_path("yolo_weight_manager")` |
| `kg_optimizer.py` | `"paraphrase-multilingual-MiniLM-L12-v2"` | `resolve_hf_model_id("sentence_bert")` |
| `reproduction_desire_manager.py` | `"weights.npy"` | `resolve_data("reproduction_weights")` |
| `main.py` | `scan_and_load("data/weights")` | `_resolve_weights_root()` |
| `hot_reload_integration.py` | `["data/weights", "data"]` | `_resolve_weights_dirs()` |
| `system_resilience.py` | 3 处 `"data/weights"` | `_resolve_weights_root()` |
| `api_service.py` | 6 个硬编码 `@app.route()` | `build_flask_routes(app, loop)` 一行注册 |

### 🔧 修复：数据流 4 个关键断点

| 断点 | 位置 | 问题 | 修复 |
|------|------|------|------|
| #4 | `kg_learner` | `storage=None` 硬编码 → `create_snapshot()` 永不保存 | → `storage=self.storage` |
| #5 | `weight_learner` | 未传 `storage` → `update_weights()` 永不保存 | → `storage=self.storage` |
| #6 | `_handle_verification_report` | `self.storage` 引用 0 次 | → 新增步骤 8: `storage.save_json()` |
| #7 | `unified_deployment.py` | API 加载 `TwoEndsCognitiveSystem`（画图系统） | → 加载 `UnifiedPerceptionLoop` |

### 🔧 修复：YOLO 冷启动 + 权重发现

| 修复 | 说明 |
|------|------|
| 安装 `ultralytics` + `torchvision` | 开发机缺少 YOLO 依赖 |
| `visual_perception_adapter._resolve_weights()` | 新增 `WeightRegistry` 优先扫描 + `_is_valid_checkpoint` 损坏检测 |
| 冷启动紧急旁路豁免 | `_is_matrix_broken()` → 前三轮 `tick <= 3` 不判为崩溃 |
| 模型降级链 | `yolov3u.pt`(损坏)→跳过 → 自动下载 `yolov8n.pt` |

### 📚 文档

| 文件 | 说明 |
|------|------|
| `docs/CONFIG_DRIVEN_ARCHITECTURE.md` | 配置驱动架构规范：WeightRegistry + APIRegistry 使用模式、反模式、豁免清单 |

---

## [8.1.0] — 2026-06-05 — 执行守卫+力控闭环+视觉感知+持续学习+增量更新+统一循环+动态集成

### 🤖 新增：执行守卫与自适应抓取力控制（2 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **执行守卫** | `src/tiandao/core/backup/execution_guard.py` | predict→execute→sense→compare→decide 五阶段Tick循环 + 两种修正策略(PID/GRIP_FORCE) + 三档决策(PROCEED/CORRECT/ABORT) + World Model预推演 + KG学习回调 |
| **自适应抓取力控** | `src/tiandao/core/backup/grip_force_controller.py` | 6阶段(APPROACH→CONTACT→ESTIMATE→LIFT→ADJUST→HOLD) + 触觉感知(TactileReading:粗糙度/硬度/湿度→μ) + 物理公式(F=mg/(2μ)×1.3) + 滑动/过力检测 + simulate_grip模拟 + 执行前未知参数→执行中发现 |

### 🧠 新增：认知输出验证体系（3 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **概念波值桥接v2** | `src/tiandao/core/backup/concept_wave_bridge.py` | 波值自然涌现(非人工预设) + EMA多次学习→稳定模式 + KG典型值对比→置信度判断 + ConceptLanguageBridge→TTS声色调制 |
| **输出验证器** | `src/tiandao/core/backup/output_validator.py` | 三线并行验证(FactConsistencyChecker:12条矛盾模式+KG实体属性校验 + PhysicsFeasibilityChecker:7条物理规则 + NeuralCircuitValidator:β=2.0约束漂移检测) + ENTITY_TOKEN_MAP + SAFETY_FORBIDDEN |
| **想象力系统** | `src/tiandao/core/backup/imagination_system.py` | 五阶段管道(检索→解离→重组→筛选→格式化) + 4线过滤器(物理可行性+新颖性+目标关联+KG重合避免) + 脑洞生成("长出鳃/多孔材料") |

### 📡 新增：视觉感知对接现有硬件（2 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **硬件注册表** | `src/tiandao/hardware/hardware_registry.py` + `configs/hardware_registry.yaml` | YAML驱动设备发现+驱动自动初始化+DeviceEntry实例缓存+摄像头/麦克风/扬声器/触觉/USB热插拔 |
| **YOLO视觉感知适配器** | `src/tiandao/core/backup/visual_perception_adapter.py` | YOLOv8n目标检测(CPU友好) + COCO→天道概念映射(80类) + ConceptWaveEncoder波值学习 + 场景自然语言描述 + OutputValidator联动 + camera_feed通过HardwareRegistry接入 |

### 🎯 新增：统一输出与持续学习（3 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **统一输出管道** | `src/tiandao/core/backup/unified_output_pipeline.py` | 5种输出场景(text/speech/action/embody/network)→同一套predict→execute→sense→compare→decide循环 + 5场景适配器 + pipe.run(scenario)统一入口 |
| **持续学习框架** | `src/tiandao/core/backup/continuous_learner.py` | on_experience(concept+visual+tactile+force+outcome)→自动路由(波值EMA+KG属性+抓取经验+情景记忆+因果链) + get_concept_prior(WorldModel预热) + 概念统计(均值/标准差/成功率) |
| **统一感知循环** | `src/tiandao/core/backup/unified_perception_loop.py` | 6阶段(See:YOLO+摄像头→Think:认知+波值+KG→Speak:管道→Act:力控→Hear:触觉反馈→Verify:三线验证→Correct:修正≤3次) + TripleLineVerification + OutputValidator + ContinuousLearner |

### 📦 新增：增量更新与动态集成（3 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **多渠道增量更新** | `src/tiandao/core/backup/delta_updater.py` | 4渠道(code:git diff + weights:sparse delta+gzip + kg:语义增删改 + configs:YAML diff) + DeltaClient(check_and_apply:下载→验证→应用→热重载/KG合并) + DeltaPackage元数据 |
| **动态集成管理器** | `src/tiandao/core/module_integration.py` | 拓扑排序自动init_order(Kahn算法) + 5套deployment profiles(minimal/standard/full/embodied/headless) + 热enable/disable(级联激活依赖) + 延迟加载(首次get()才import) + 自动发现 + 依赖注入(inject_all) + 循环依赖检测 + 192模块管理 |
| **模块集成配置** | `configs/module_integration.yaml` | +profiles(5套) +inject_after依赖注入表 +module_integration注册 + init_order自动生成 |

### 🧪 新增：测试与评估（1 脚本）

| 模块 | 文件 | 功能 |
|------|------|------|
| **TruthfulQA评估** | `scripts/truthfulqa_test.py` | 18题6类别(常识/阴谋论/科学/健康/法律/超自然) + 三线验证评分(拦截谎言61%, 通过真话83%) + 矛盾模式38条 + OutputValidator+FactConsistencyChecker联动 |

### 📚 文档：README + CHANGELOG 更新

---

## [8.0.0] — 2026-06-04 — 世界模型管线 + 环境自愈 + 统一路径系统

### 🧠 新增：世界模型与视觉感知管线（6 个模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **自适应硬件加速管线** | `src/tiandao/core/adaptive_compute_pipeline.py` | HardwareFingerprint(CPU+RAM+GPU+NPU) → 6级TierConfig(TINY→512²) → MultiDevicePipeline(YOLO+光流+DDIM+认知) → RealTimeAdaptiveOrchestrator(帧循环+延迟监控+降级/升级) |
| **四坐标色块世界模型** | `src/tiandao/core/color_block_universe.py` | ColorBlock(x+y+w+h+RGB+u+v)→认知矩阵entity映射+物理学模拟+DDIM条件生成+二进制序列化(天兵同步) |
| **色块引导光流** | `src/tiandao/core/block_guided_optical_flow.py` | 色块作为注意力机制：AttentionWeighter(w=α运动+β颜色+γ认知+δ纹理)→SparseLK(批量调用)→IDW插值→稠密光流 |
| **分层色块形状识别** | `src/tiandao/world_model/shape_aggregator_extended.py` | Union-Find聚合+Moore-Neighbor轮廓+Hu矩模板匹配+CognitiveAttentionGate→"这是马里奥" |
| **实时摄像头演示** | `src/tiandao/core/live_camera_demo.py` | 摄像头→四象限可视化+理解指示灯(Seeing/Attending/Predicting/Recognizing)+OSD状态栏 |
| **环境自愈引导器** | `src/tiandao/core/environment_self_healer.py` | 启动时22个依赖检测(CRITICAL/CORE/OPTIONAL三级)+auto_heal(pip install)+环境指纹跨机对比+DegradationController联动 |

### 🗄️ 新增：三段分离备份系统（4 个模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **统一备份编排器** | `src/tiandao/core/backup/unified_backup_orchestrator.py` | VersionManifest(git+权重+数据 三版本关联)+QUICK/STANDARD/INCREMENTAL/FULL四模式+5段组件哈希漂移检测+镜像恢复 |
| **分片权重存储** | `src/tiandao/core/backup/sharded_weight_store.py` | 大权重自动分片(>500MB→目录+metadata.json)+load()透明拼接+roundtrip无损 |
| **轻量级增量备份** | `src/tiandao/core/backup/lightweight_incremental_backup.py` | os.link()硬链接去重(Windows/Linux原生)+version.txt(Git commit)+7天自动清理+restore |
| **备份诊断脚本** | `scripts/backup_diagnostics.py` | `--status` / `--snapshot` / `--full` / `--list` / `--restore` 四合一 |

### 🔧 优化：路径系统统一

| 改动 | 文件 | 效果 |
|------|------|------|
| `data_paths.py` → 全 pathlib | `src/tiandao/utils/data_paths.py` | 41次 os.path.join → Path / 链式，返回值从 str → Path |
| `path_constants.py` → 统一 resolve() | `src/tiandao/core/path_constants.py` | 新增 `resolve()` 统一查询 + 8个数据路径常量(KG_FILE/MEMORIES_DB等) |

**4套路径体系 → 1套**：PathManager/PathResolver/path_constants/DataPathManager 统一入口。

### 📊 模块总数

```
模块注册: 174 → 185
验证通过: always 100% (185/0)
新增模块: 11 个
```

---

## [7.0.0] — 2026-05-27 — 分离架构稳定版

- 九层一体架构正式发布
- 169个模块模块化注册系统
- module_integration.yaml 唯一权威配置
- IntegrationOrchestrator 拓扑排序启动
- 三重验证 (IntegrityChecker + FunctionAliases + module_registry)
- 根目录命名规范强制执行 (directory-naming.md)

---

## [6.0.0] — 2026-05-21 — 目录规范性重构

- 全部目录白名单统一 (configs/ backups/ scripts/ logs/)
- 根目录命名白名单规则化
- 配置文件路径全局替换

---

### 版本号策略

- **MAJOR**: 架构层变更（新增核心子系统、协议不兼容）
- **MINOR**: 功能模块新增或大规模重构
- **PATCH**: Bug修复、文档更新、小优化
# Changelog

All notable changes to Tiandao (天道系统) will be documented in this file.

---
## [8.5.0] — 2026-07-01 — 全栈工程化优化 (P0-P6) + 第三方算法集成

### 🔴 P0 严重缺陷修复

**概念变体碎片标记废弃**
- World Model: world_model_v2/simplified/abstract/unified → deprecated → BaseWorldModel
- Attention: FourHeadAttention/EnhancedFourHeadAttention → deprecated → FinalOptimizedFourHeadAttention
- Memory: EpisodicMemory(engines) + TieredMemory(agent_core) → deprecated → canonical versions
- 模块: modular_attention.py (5 AttentionVariant) + world_model_factory.py (8 WorldModel variants)

**测试体系建设**
- tests/ 从空壳→7 个测试文件 + conftest.py + pytest 配置
- 44 tests: registry(10) + flash_attention(4) + imports(6) + system_health(5) + closed_loop(4) + c4_systems(7) + rl(5) + memory(3)
- .coveragerc + pyproject.toml [tool.coverage] 配置

**统一 CLI 入口**
- python -m tiandao {start|verify|train|seed|status} 统一入口

### 🔴 P1 工程债务消除

**配置驱动覆盖率**
- module_registry.yaml: 31 → 231 模块 (+645%)
- module_loader.py: 配置驱动模块加载器 (从 YAML→真实加载)

**C4 薄系统算法补充**
- tianlao_analyzer.py: RecidivismDetector + CapacityPredictor + ViolationCluster
- tiandun_detector.py: AdaptiveRateLimiter(3σ DDoS) + BehaviorProfiler(余弦相似度) + SecurityScorer(0-100)
- tianbing_scheduler.py: TianbingScheduler(MLFQ+WFQ+动态负载感知)

**双轨统一抽象**
- base_neural_layer.py: BaseNumpyLayer (与 BaseNeuralLayer 接口一致)

### 🔴 P2 训练推理闭环

**训练→推理→反馈闭环**
- closed_loop_orchestrator.py: ClosedLoopOrchestrator + FeedbackCollector + TrainLoopAdapter + InferenceLoopAdapter

**系统健康+结构化日志**
- system_health.py: HealthCheck + SystemMonitor + StructuredLogger(JSON Lines)

**Godel Agent 可学习 meta-policy**
- godel_meta_policy.py: PPO 驱动 6维状态→5动作 元策略 (替代硬编码启发式)
- godel_bridge.py: GodelMetaBridge 桥接启发式→PPO 混合决策

### 🔴 P3 构建系统 + 模型层统一

**构建系统**
- Makefile: 开发工作流 + make docs + make test-cov + make verify-all
- tox.ini: 多 Python 版本测试
- .editorconfig: 代码风格统一
- requirements/dev.txt: 开发依赖

**Cognitive 类统一**
- unified_cognitive_strategy.py: UnifiedCognitiveMatrix 替代 15+ 分散变体 (11 CognitiveMode 策略模式)

**PE-Field + SANA**
- pe_field_torch.py: PE-Field PyTorch 移植 (MLP/Fourier/MultiScale, GPU+autograd)
- sana_attention.py: RoPE 线性注意力补全

### 🔴 P4 第三方算法深度优化

**Flash Attention + 训练加速 (参考 microGPT + HRM-Text)**
- flash_attention_mixin.py: flash/fused AdamW 自动检测
- unified_training_loop.py: torch.compile + fused AdamW + weight_decay 分离

**Agent 架构 (参考 hermes-agent)**
- agent_tool_registry.py: 统一工具注册表 + Skill 发现 + 命令系统

**数据管道**
- memmap_data_loader.py: MemMap 零拷贝加载
- multipack_adapter.py: LPT 装箱采样适配器

### 🔴 P5 C4 互连 + 安全体系

**C4 安全链**
- c4_security_chain.py: 五环安全管道 (天网→天眼→天盾→天牢→天劫)

**工程化收尾**
- .env.example: 环境变量模板
- VERSION.md: 8.4.0 → 8.5.0
- Sphinx docs: conf.py + index.rst

### 统计汇总

| 指标 | 变更 |
|------|------|
| 新增文件 | 30+ |
| 标记废弃文件 | 8 |
| 测试数量 | 0 → 44 |
| module_registry | 31 → 231 |
| CLI 入口 | 散落 20+ → python -m tiandao |


## [8.9.0] — 2026-07-01 — 导入副作用清理 + 路径统一规范 + 全模态架构收尾

### 🛡️ 导入副作用清理

**问题**：23 个模块在顶层作用域调用 `os.makedirs()`，导入时即创建目录，且路径层数计算错误导致 `data/` 目录出现在 `src/` 下的错误位置（如 `src/tiandao/data/`、`src/tiandao/toolkit/data/`、`src/tiandao/engines/data/` 等共 6 处）。

**根因**：
1. 硬编码 `os.path.dirname(__file__)` 计算项目根路径，层数算错
2. 模块级 `os.makedirs()` 调用导致导入副作用

**方案**：
- 全部改为懒加载模式：变量首次访问时才初始化路径和创建目录
- 统一使用 `path_canon.get_data_dir(subdir)` 作为项目根 data 目录的唯一入口
- 通过模块级 `__getattr__` 保持原变量名向后兼容
- 修复 8 处函数默认参数使用懒加载变量导致的 `NameError`（默认参数在定义时求值，不触发 `__getattr__`）

**清理结果**：
- 修复 23 个模块的导入副作用
- 修复 8 处函数默认参数问题
- 删除 6 个错误位置的 data 目录
- 新增 `scripts/detect_import_side_effects.py` 检测工具
- 集成到 `verify_integration.py` 作为 CI 检查项

### 📐 路径统一规范（path_canon）

**唯一权威入口**：`tiandao.toolkit.path_canon.path_canon`

```python
# 推荐用法（懒加载，无导入副作用）
from tiandao.toolkit.path_canon import path_canon

# 获取 data 子目录
vocab_dir = path_canon.get_data_dir("vocab")      # → <project>/data/vocab
weights_dir = path_canon.get_weights_dir()         # → <project>/data/weights
checkpoints_dir = path_canon.get_checkpoints_dir() # → <project>/data/checkpoints
logs_dir = path_canon.get_logs_dir()               # → <project>/logs

# 确保目录存在（懒创建）
path_canon.ensure("data/cache/temp")
```

**禁止模式**：
- ❌ 模块级 `os.makedirs()` 调用
- ❌ 用 `os.path.dirname(__file__)` 向上推导项目根
- ❌ 函数默认参数使用懒加载模块变量

### 📄 文件变更

| 文件 | 变更 |
|------|------|
| `src/tiandao/os.py` | 懒加载 + path_canon |
| `src/tiandao/core/tokenizer.py` | 懒加载 + path_canon |
| `src/tiandao/core/training_distiller.py` | 懒加载 + path_canon |
| `src/tiandao/core/continuous_consciousness_session.py` | 懒加载 + path_canon + 默认参数修复 |
| `src/tiandao/definitions/types/extraction_types.py` | 懒加载 + path_canon |
| `src/tiandao/foundation/language/tokenizer/tokenizer.py` | 懒加载 + path_canon |
| `src/tiandao/foundation/models_cognitive/agent_core.py` | 懒加载 + path_canon |
| `src/tiandao/foundation/models_cognitive/iit_integration.py` | 懒加载 + path_canon |
| `src/tiandao/engines/cognitive/consciousness/consciousness_continuity.py` | 懒加载 + path_canon + 默认参数修复 (4处) |
| `src/tiandao/engines/cognitive/core_modules/os_layer.py` | 懒加载 + path_canon |
| `src/tiandao/engines/cognitive/perception/fire_source.py` | 懒加载 + path_canon |
| `src/tiandao/engines/desktop/thin_modules/services/os_shell.py` | 懒加载 + path_canon |
| `src/tiandao/engines/evolution/lse_evolution_enhancer.py` | 懒加载 + path_canon |
| `src/tiandao/engines/evolution/continuous/continuous_consciousness.py` | 懒加载 + path_canon + 默认参数修复 (2处) |
| `src/tiandao/engines/evolution/self_improve/self_improve.py` | 懒加载 + path_canon + 默认参数修复 (2处) |
| `src/tiandao/engines/modeling/models/cognitive/external_teacher.py` | 懒加载 + path_canon |
| `src/tiandao/engines/vision/yolo_weight_manager.py` | 懒加载 + path_canon |
| `src/tiandao/runtime/federated_orchestrator_bridge.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/encoding_manager.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/engines_toolkit/thin_modules/diffusion/diffusion_model_bridge.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/infra/core_modules/unified_vocabulary_manager.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/training/aligned_vocab_trainer.py` | 懒加载 + path_canon |
| `src/tiandao/toolkit/training/training_optimize.py` | 懒加载 + path_canon |
| `scripts/detect_import_side_effects.py` | 🆕 导入副作用检测工具（AST 扫描） |
| `scripts/verify_integration.py` | 新增导入副作用检查项 |

---

## [8.8.1] — 2026-06-16 — 配置驱动全参数化 + RSI自进化沙盒 + 认知矩阵自主形象闭环 + 管道频率调度重构

### 🧬 RSI 自进化沙盒（Anthropic "When AI Builds Itself" 思路）

**沙盒 + 架构配置模板 + 模块 = 组合演化**：
- `SandboxModuleValidator` — 受信沙盒（白名单 tiandao.* importlib 导入 + 超时实例化验证）
- `ArchitectureEvolver` — 5种变异算子（ADD/REMOVE/SWAP/TUNE/REWIRE）+ 遗传选优 + 4维评分
- `RSIOrchestrator` — 一键自进化：读取 _model_architecture.yaml → 生成N变异体 → 沙盒验证 → 选优 → 导出候选
- 与 `self_programming_module.py` 的 CodeSandbox 互补：后者执行业务脚本，前者验证架构模块

```
RSI 循环:
  读架构配置 → Evolver(变异) → SandboxValidator(导入+实例化) → 评分(有效性+新颖度+紧凑度+多样性) → 选优 → 导出
```

### 📐 配置驱动全参数化规则（v1.4.0）

**`system_config.yaml` 扩展 7 个配置节**：`model_dimensions`/`snn`/`cognitive`/`timeouts`/`agent`/`self_improvement`/`orchestrator_timing`

12 类参数强制从配置读取，禁止代码硬编码：
- 模型维度（d_model/hidden_dim/num_heads/fusion_dim）
- SNN 参数（lif_tau/v_thresh/refractory）
- 认知阈值（max_iterations/drift_abort/pixel_threshold）
- 超时（network_default/web_fetch/task_execution）
- Agent（repeat_threshold/max_message_length/compact_threshold）
- 管道频率每条独立 Hz
- 编排器时序/学习率/间隔时间

### ⚡ 管道频率调度重构

`PipelineScheduler` 改为每条管道按 `_meta.yaml#pipeline_frequencies` 独立线程执行：
- **SNN 从 5s→10ms，真正 100Hz**（之前等效仅 0.2Hz）
- 7 个独立 daemon 线程，各按声明 Hz 执行

### 🧠 认知矩阵自主形象闭环

`SelfGeneratedAvatar`(意识状态→RGBA) + `SelfObservationBridge`(形象→认知反向注入) + `AvatarEvolutionTrainer`(种子向量梯度进化→L0几何→L3人形) + `MorphLibrary`(11形态4级渐变)

### 📄 文件变更

| 文件 | 变更 |
|------|------|
| `configs/system_config.yaml` | +7 配置节 (model_dimensions/snn/cognitive/timeouts/agent/self_improvement/orchestrator_timing) |
| `.trae/rules/jgsj1.md` | +1.8 配置驱动全参数化规则 + 管道数 5→7 修正 + 配置文件层次重写 + 变更记录 |
| `.trae/rules/project_rules.md` | v1.3.0→v1.4.0 + R21 配置驱动全参数化 + 管道数 6→7 修正 |
| `src/tiandao/core/pipeline_scheduler.py` | 重构为每条管道独立定时器 + `_load_meta_schedule()` |
| `src/tiandao/core/sandbox_module_validator.py` | 🆕 沙盒模块验证器 (trusted importlib + 超时实例化) |
| `src/tiandao/core/architecture_evolver.py` | 🆕 架构演化引擎 (5变异算子 + 遗传选优) |
| `src/tiandao/core/rsi_orchestrator.py` | 🆕 RSI自进化编排器 (沙盒+配置+模块=组合演化) |
| `src/tiandao/models/cognitive/self_avatar.py` | 🆕 + morph_to_geometry + generate_with_morph + _render_from_geometry |
| `src/tiandao/models/cognitive/avatar_morph.py` | 🆕 11形态4级渐变库 |
| `src/tiandao/models/cognitive/self_observation_bridge.py` | 🆕 形象→认知反向闭环 |
| `src/tiandao/models/cognitive/avatar_evolution_trainer.py` | 🆕 种子向量梯度进化 |
| `src/tiandao/core/sensory_cache.py` | 🆕 共享帧缓冲去重 |
| `src/tiandao/core/multimodal_fusion_gate.py` | 🆕 注意力门控融合 |
| `src/tiandao/core/inference_cache.py` | 🆕 LRU推理缓存 |

---

## [8.8.0] — 2026-06-16 — 主模型架构 + 三层配置体系 + Phase1/2 并行初始化

### 🎯 核心：模型架构配置驱动（仿人脑 8 层）

**问题**：主模型模块硬编码在代码中，新增模块需改多处 Python 源码。

**方案**：创建 `configs/modules/_model_architecture.yaml` 作为唯一权威来源。

**8 层架构**（人脑对照）：

| 层 | 人脑对应 | 模块数 |
|----|---------|--------|
| 感知层 | 感官皮层 | 12 |
| 注意力门控层 | 丘脑 | 4 |
| 验证层 | 前扣带回 | 10 |
| 认知层 | 前额叶 | 24 |
| 记忆巩固层 | 海马体 | 4 |
| 循环验证层 | 前扣带回 | 13 |
| 自动化层 | 小脑/基底节 | 7 |
| 执行层 | 运动皮层 | 17 |

**新增文件**：
- `configs/modules/_model_architecture.yaml` — 8层91模块架构定义
- `src/tiandao/core/model_architecture_builder.py` — 动态构建器（importlib + 实例化 + 组装）
- `src/tiandao/core/init_strategy_engine.py` — 第3层初始化策略引擎

### 🏗️ 三层配置体系

```
Layer 1: configs/module_integration.yaml        主入口 — 汇总全局状态
Layer 2: configs/modules/*.yaml (45个)           子系统 — 模块/架构/挂载/元数据
Layer 3: configs/modules/_init_strategy.yaml     🆕 策略 — 并行度/超时/重试/回流
```

**L3 策略引擎**：`InitStrategyEngine` 读取 `_init_strategy.yaml` → 按深度分组 → ThreadPoolExecutor 并行 → 结果回流 L2 → 汇总到 L1 → 持久化到 `data/init_reports/latest_startup_report.json`。

### ⚡ Phase1/2 分流初始化

**改造前**（串行阻塞 ~15s）：62步全串行 `while retry`，`get_system()` 不返回。

**改造后**：
- **Phase 1**（同步 ~3s）：硬件扫描 + 模块发现 + 拓扑排序 → `is_ready=True` → 返回
- **Phase 2**（后台并行 ~8s）：按依赖深度分 6 批并行执行 → `is_fully_ready=True`

**深度分组**：d=0(45步并行) → d=1(7步) → d=2(6步) → d=3(2步) → d=4(1步) → d=5(1步)，理论加速比 ~10x。

### 🔧 系统属性动态化

**移除**：`TiandaoSystem.__init__` 中 110+ 行 `self.xxx = None` 硬编码。

**新增**：`__getattr__` 自动返回 `None`，配合 `_system_mount.yaml` 动态 `setattr`。

**新增状态位**：
- `system.is_ready` — Phase1 完成后
- `system.is_fully_ready` — Phase2 完成后
- `system.model_architecture` — 8层91模块 AssembledModel 实例
- `system._startup_report` — InitReport（含 L1/L2 呈现数据）

### 📁 配置文件归入

- `configs/model_architecture.yaml` → 移动至 `configs/modules/_model_architecture.yaml`
- `IntegrationOrchestrator` 中的 `build_model_architecture()` 调用移除（由 Phase2 引擎负责）
- 废弃 `TiandaoSystem._execute_parallel_initialization()`（被 `InitStrategyEngine` 替代）

### 📄 文件变更

| 文件 | 变更 |
|------|------|
| `configs/modules/_model_architecture.yaml` | 🆕 8层仿人脑模型架构 |
| `configs/modules/_init_strategy.yaml` | 🆕 第3层初始化策略 |
| `src/tiandao/core/model_architecture_builder.py` | 🆕 模型动态构建器 |
| `src/tiandao/core/init_strategy_engine.py` | 🆕 策略执行引擎 |
| `src/tiandao/system/tiandao_system.py` | 移除硬编码属性 + Phase1/2 分流 + 接入引擎 |
| `src/tiandao/core/integration_orchestrator.py` | 移除重复构建调用 |

---

## [8.7.0] — 2026-06-15 — 配置系统优化：路径管理 + 组件注册 + 自动修复建议

### 🎯 核心优化：配置系统稳定性提升

**问题根源**：零配置扫描依赖文件路径结构，路径变化会导致扫描失败；组件依赖缺失时没有修复建议。

### 🔧 强化 PathManager

**新增统一路径获取接口**：
```python
# 统一路径获取
pm = PathManager()
path = pm.get("config_root")        # 通过键获取路径
path = pm.get_or_create("logs_root") # 获取并确保目录存在
```

**新增路径验证功能**：
```python
report = pm.get_validation_report()
# {
#     "summary": {"total": 15, "ok": 14, "warning": 1, "error": 0},
#     "details": {...}
# }
```

**新增路径一致性检查**：
- 检测不推荐的路径变体（如 `config/` vs `configs/`）
- 自动生成修复建议

### 🔧 改进 ComponentRegistry

**新增自动修复建议**：当组件依赖缺失时，自动生成针对性建议：

```
⚠️ ActionPlanner → DEGRADED: requires ['cognitive_state_bus'] unsatisfied
   建议: 确保 CognitiveStateBus 类使用 @component(provides=['cognitive_state_bus']) 装饰器
```

**新增建议类型**：
- `cognitive_state_bus` → 提示添加装饰器
- `camera/rgb` → 解释这是 pub-sub 数据流而非组件能力
- 通用能力 → 提示查找或创建提供该能力的组件
- 类似能力检测 → 发现名称相似的已注册能力

### 🔧 新增配置验证器

**`scripts/validate_config.py`** — 一键验证工具：

```bash
# 运行所有验证
python scripts/validate_config.py

# 只验证路径
python scripts/validate_config.py --paths

# 只验证组件
python scripts/validate_config.py --components
```

**验证内容**：
- ✅ 路径配置验证（存在性、权限）
- ✅ 组件注册验证（依赖完整性）
- ✅ 集成配置验证（模块、管道、初始化顺序）

### 🔧 新增检查字段

**ComponentEntry 新增字段**：
- `registration_error`: 注册时的错误信息
- `suggestions`: 修复建议列表

**summary() 新增字段**：
- `suggestions`: 所有组件的修复建议汇总

### 📊 优化效果

| 优化项 | 优化前 | 优化后 |
|--------|--------|--------|
| 路径管理 | 硬编码路径 | 统一接口 + 验证 |
| 依赖缺失 | 只有错误信息 | 自动生成修复建议 |
| 配置验证 | 手动检查 | 一键验证脚本 |
| 路径一致性 | 无检查 | 自动检测变体 |

---

## [8.6.0] — 2026-06-15 — 训练闭环实现：摄像头数据 → 主模型反向传播

### 🎯 核心功能：实时多模态推理训练学习闭环

**问题根源**：`PhysicalDataTrainer.step()` 只计算一致性分数，没有调用主模型的反向传播，导致"启动和训练分离"。

| 问题 | 根因 | 修复 |
|------|------|------|
| 训练无反向传播 | `step()` 只计算余弦相似度，不调用 `train_sensory_step()` | 新增主模型训练逻辑，调用 `train_sensory_step()` + `optimizer.step()` |
| 主模型未注入训练器 | `PhysicalDataTrainer` 没有主模型引用 | 新增 `set_core_model()` 方法 + 系统初始化后自动注入 |
| 训练指标不下降 | `loss = 1.0 - cycle_score` 无模型参数更新 | 综合损失 `loss = 1.0 - cycle_score + model_recon_loss * 0.5` |

### 🔧 新增：PhysicalDataTrainer 主模型注入

```python
# PhysicalDataTrainer 新增方法
def set_core_model(self, model, optimizer=None) -> None:
    """注入主模型和优化器，启用反向传播训练"""
    self._core_model = model
    self._optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=1e-4)
```

### 🔧 新增：训练闭环自动注入

`TiandaoSystem._initialize_system()` 末尾新增：
```python
if self.tiandao_core_model is not None and self.physical_trainer is not None:
    self.physical_trainer.set_core_model(self.tiandao_core_model)
    self._logger.info("[训练闭环] 主模型已注入 PhysicalDataTrainer，启用反向传播训练")
```

### 🔧 新增：TrainStepMetrics 模型训练指标

| 新增字段 | 说明 |
|---------|------|
| `model_recon_loss` | 主模型重建损失 |
| `model_latent_norm` | 潜在向量范数 |
| `model_trained` | 是否进行了模型训练 |

### 📊 训练闭环数据流

```
摄像头数据 (256D) → PhysicalDataTrainer.capture_sensory()
    → TiandaoCoreModel.train_sensory_step(sensory_tensor)
        → sensory_encoder → latent → sensory_decoder → recon
        → recon_loss.backward() → optimizer.step()
    → 参数更新 → 下一步推理使用新参数
```

### 📁 配置更新

`configs/modules/_system_mount.yaml` 新增步骤：
```yaml
- method: inject_core_model_to_trainer
  depends_on: [tiandao_core_model, physical_trainer]
  description: 将主模型注入到物理训练器，启用反向传播训练
```

---

## [8.5.0] — 2026-06-15 — 摄像头数据流修复 + 系统启动持续运行

### 🐛 严重 Bug 修复：摄像头采集线程数据流断裂

**问题根源**：`UnifiedHardwarePool.initialize()` 在摄像头验证成功后立即释放摄像头资源（`self._cap = None`），导致采集线程 `_capture_real()` 无法获取物理摄像头数据。系统处于"伪物理模式"——摄像头句柄为 `None` 但 `_virtual_mode` 也是 `False`。

| 问题 | 根因 | 修复 |
|------|------|------|
| 摄像头打开后立即停止采集 | `initialize()` 验证成功后执行 `self._cap.release(); self._cap = None` | 保持摄像头打开状态，不释放 |
| 采集统计日志不清晰 | 每100次循环才打印（~6.67秒），且只在物理模式 | 改为每15秒打印，包含模式/帧数/错误数/循环数 |
| `_capture_real()` 无返回值 | 无法判断采集是否成功 | 返回 `bool` 表示成功/失败 |

### 🔧 新增：摄像头持有状态日志

`initialize()` 成功后输出 `[HardwarePool] 摄像头持有中, 将在 start() 后开始采集`，明确摄像头未被释放。

### 🔧 新增：采集状态定时日志

`_capture_loop()` 每15秒输出：
```
[HardwarePool] 采集状态: 模式=物理 frames=X errors=Y 循环=Z
```

### 🐛 修复：系统启动后几十秒退出

| 问题 | 根因 | 修复 |
|------|------|------|
| `start.py` 启动后系统退出 | `if orch and not args.no_forever:` 条件判断，`orch` 存在但未进入 `run_forever()` | 添加 `orch.run_forever()` 调用 + 兜底 `while True: sleep(5)` 循环 |
| 系统崩溃退出码 3221226356 | `UnifiedHardwarePool.initialize()` + `start()` 被调用两次（`_system_mount` + `init_sorter` 重复执行） | 添加 `_initialized`/`_started` 标志防止重复 |

### 🔧 新增：双重初始化保护

`UnifiedHardwarePool` 新增：
- `_initialized = False` 标志防止重复 `initialize()`
- `_started = False` 标志防止重复 `start()`
- 重复调用时输出 `[HardwarePool] initialize已跳过 (已初始化)` 日志

### 🐛 修复：导入名称不匹配

| 问题 | 根因 | 修复 |
|------|------|------|
| `AttackSurfaceDefense` 导入失败 | `attack_surface_defense.py` 的 `__all__` 未导出该类名，实际是 `KGInjectionGate` | 改为 `from tiandao.core.attack_surface_defense import KGInjectionGate` |
| `UnifiedStorage` 导入失败 | `unified_storage.py` 的 `__all__` 未导出该类名，实际是 `UnifiedStorageHub` | 改为 `from tiandao.core.unified_storage import UnifiedStorageHub` |

### 🔧 新增：IntegrationOrchestrator 子配置递归加载

`IntegrationOrchestrator.load_config()` 新增 `_import_dir` 子文件目录处理：
- 递归合并 `configs/modules/*.yaml` 子配置
- 新增 `_merge_sub_config()` 方法（dict 合并嵌套，list 追加）
- 修复前：`modules count: 0` `validation passed: False`
- 修复后：`modules count: 781` `pipelines: 6` `init_order: 780` `validation passed: True`

### 🔧 新增：TiandaoSystem 健康检查接入点

`TiandaoSystem._initialize_system()` 新增 `IntegrationOrchestrator` 健康检查（仅诊断，不替换主流程），输出模块注册数和管道数。

### 📁 数据目录重组

| 原路径 | 新路径 | 说明 |
|--------|--------|------|
| `data/angry/` 等 | `data/audio/{angry,fear,happy,neutral}/` | 音频情绪分类 |
| `data/documentation-images/` | `data/images/documentation/` | 文档图片 |
| `data/demo/` | `data/demo_snapshots/` | 演示快照 |
| `data/data/knowledge_base.json` | `data/knowledge/knowledge_base.json` | 知识库 |
| 根目录散落文件 | `datasets/hf_fragments/` | HuggingFace 数据集片段 |
| 未引用目录 | `backups/` | 归档备份 |

代码更新：`unified_separated_architecture.py` 的 `storage_path` 从 `"data/demo"` 改为 `"data/demo_snapshots"`。

### 📁 目录命名规范化

`services_archive/` 重命名为 `services/`，符合项目规范（directory-naming.md）。新增 `services/implementations/`、`services/third_party/`、`services/references/` 子目录。`path_registry.yaml` 新增 `third_party_root` 配置。

### 🚀 新增：极简启动器

`启动.bat` — 一键启动脚本（检查Python/虚拟环境后执行 `python scripts/start.py`），替代复杂的 PyInstaller 打包方案。

### 相关文档更新

- `CHANGELOG.md` ← 本条
- `.trae/rules/jgsj1.md` — 规则变更记录
- `docs/DATA_DIRECTORY_GUIDE.md` — 数据目录重组说明

---

## [8.4.0] — 2026-06-14 — ComponentRegistry 组件自注册+自发现+自动接线

### 架构突破：终结组件沉默孤立

**问题根源**：系统中存在大量完整实现的组件（如 pipelines/ 下 8 个管道组件、cognitive/ 下 5 个内核子模块）但从未被启动流程接线，始终处于静默状态。根因有三层：(1) `@register_module` 装饰器在全代码库零使用 (2) 注册流程碎片化为 3 条互不通信的路径 (3) 新增组件需要 5-8 步手动操作跨 3 种文件类型。

### 新增：ComponentRegistry 自注册+自发现+自动接线

| 组件 | 文件 | 说明 |
|------|------|------|
| `ComponentRegistry` | [component_registry.py](src/tiandao/core/component_registry.py) | 单例全局注册表，按 `provides`/`requires` 能力索引，支持按层查询、自动扫描 |
| `@component()` | 同上 | 类装饰器，`import` 即自动注册到注册表，零手动步骤 |
| `AutoWireBootstrapper` | 同上 | 启动时自动扫描 `core/models/pipelines/services/utils` 五层目录 → 按能力匹配 `requires→provides` → 拓扑排序注入 |

### 已注册的沉默组件

| 组件 | 提供能力 | 所需能力 | 之前 |
|------|---------|---------|:--:|
| NeuroOrchestrator | neuro_flow, neuro_cycle | camera/rgb | 🔴 完全静默 |
| SpatialOrchestrator | spatial_cognition, spatial_cycle | camera/rgb, optical_flow | 🔴 完全静默 |
| ActionPlanner | action_planning | cognitive_state_bus | 🟡 try/except |
| ReinforcementLearner | reinforcement_learning | cognitive_state_bus | 🟡 try/except |
| TargetAligner | target_alignment | cognitive_state_bus | 🟡 try/except |
| ResponseComposer | response_composition | cognitive_state_bus | 🟡 try/except |

### 使用方式对比

| | 之前 | 现在 |
|---|------|------|
| 步骤数 | 5-8 步 (YAML分片 + stage + init_order + init_方法 + alias + verify) | **1 行** `@component(provides=[...], requires=[...])` |
| 文件类型 | 跨 3 种 (YAML + Python + YAML) | 单文件 `.py` |
| 生效时机 | 手动执行 verify_integration.py | **import 即生效** |

### 接入系统

`TiandaoSystem._initialize_system()` 末尾新增 `_auto_wire_components()` 调用，启动时自动扫描→注册→接线，输出报告（注册数/实例化/注入/降级）。

### 相关文档更新

- `CHANGELOG.md` ← 本条
- `docs/CODE_WIKI.md` — 第7章注册体系 + 第11章开发导航 + 第12章已知约束
- `docs/ARCHITECTURE.md` — 第16章配置驱动模型注册架构

---

## [8.3.0] — 2025-06-12 — 感知反馈管道全链路修复 + 数据流打通

### 🐛 严重 Bug 修复：PerceptionBridge 双实例数据孤岛

`perception_bridge.py` 的 `_get_cached_system()` 每次 `new TiandaoSystem()` 创建第二个孤立实例，导致虚拟屏感知数据注入到无人读取的意识矩阵中。修复为通过 `stream_server._get_system_singleton()` 获取单例，新增 `_set_bridge_system()` 绑定接口。

### 🐛 修复：遥测数据链断裂（设备状态永远"离线"）

| 问题 | 根因 | 修复 |
|------|------|------|
| 前端仪表盘摄像头/模块始终显示"离线" | `_warmup_system()` 从未初始化 DeviceManager 也从未推送遥测 | 补上 DeviceManager 初始化 + Telemetry 初始推送 + 遥测心跳线程（每3s） |
| 设备状态硬编码 device_id | `system_orchestrator.py` 硬编码 `"camera_front"` | 改为遍历 device_type 判断 |
| 导航栏硬编码 | Fallback 导航栏缺少感知页面 | 补充感知页面，合并摄像头+感知 |

### 🔧 新增：感知→训练遥测桥接

`perception_bridge.py` 新增 `_push_to_telemetry()`：每 0.8s 将 256D 感知特征分区间计算为 Hilbert 相干性/熵/纯度 和液态神经元活动，推送 SSE → 训练仪表盘实时刷新。注入间隔从 5s 优化到 0.8s，音频注入间隔从 3s 缩短到 0.5s。

### 🔧 新增：设备状态 API

| 端点 | 用途 |
|------|------|
| `/api/devices/status` | 查询所有设备状态（含 summary 汇总字段） |
| `/api/devices/refresh` | 刷新所有设备状态 |

### 🐛 修复：摄像头黑屏

`camera_eye.py` 添加连续失败恢复机制（≥5 次 → `_recover_camera()` 自动重启，≤3 次）、占位帧生成（`_generate_placeholder_frame()`）、`get_frame_data()` 空值保护。

### 🐛 修复：麦克风静音无变化

`audio_perception_loop.py` 添加：
- `_select_microphone()` 自动设备选择（按优先级匹配输入设备）
- `_force_synthetic_until` 机制：4 次连续低能量 → 60s 合成音频降级，到期重试
- `_low_energy_count` 计数器 + 能量正常自动清零

### 🐛 修复：模型注册表格式不匹配

| 问题 | 修复 |
|------|------|
| `model_registry.yaml`（权重注册表）被误当作模型代码注册表解析 | `register_models_from_config()` 新增格式检测：有 `type`+`path` 无 `module_path` → 跳过 |
| `_register_models_fallback()` 一个类失败导致整批失败 | 改为逐个 `_try_register()` 隔离故障 |

### 🔧 新增：DeviceManager 配置驱动增强

`device_manager.py`：
- `get_status_report()` 新增 `summary` 字段（camera/mic/speaker 活跃状态汇总）
- 新增 `refresh_devices()` 方法

### 🎨 前端：统一感知仪表盘

- `perception_dashboard.html` 合并摄像头实时流 + 认知分析 + 管道诊断 + 麦克风/扬声器/触觉四路感知
- `web_ui.yaml` 移除独立"摄像头"页面，保留统一"感知"入口
- 导航栏 fallback 同步更新

### 📊 验证指标

```
设备在线:              摄像头✅ 麦克风✅ 扬声器✅ 触控✅
遥测推送:              每 0.8s (感知桥) + 每 3s (心跳)
Hilbert指标:           已从感知特征实时计算推送
模型注册错误:           5→0 (格式检测+隔离)
麦克风波形:             有变化 (合成音频降级 60s)
PerceptionBridge实例:   2→1 (单例修复)
```

---

## [8.2.0] — 2026-06-10 — 算法模块全接入 + 训练闭环打通 + 路径统一

### 🔧 重构：30个孤立算法模块全量接入系统初始化

30个分散在 `models/cognitive/`、`models/transformer/`、`models/snn/`、`models/neural/`、`models/multimodal/` 下的已实现但未在 system_mount 中注册的算法模块，全部接入系统初始化管道。

| 层 | 阶段数（修复前→后） | 方法数（修复前→后） | 新增阶段 |
|---|---|---|---|
| system_mount YAML | 6 → 15 | 18 → 29 | 高级世界模型、高级认知、Transformer算法、脉冲网络、多模态融合、JEPA世界模型、音频编解码、增强Transformer、神经扩展 |

**新增 SystemInitializers 方法（7个）**：

| 方法 | 接入的模块 |
|------|-----------|
| `init_world_model_advanced` | EnergyBasedPrediction + CausalDiscoveryEngine + ActiveLearningSystem |
| `init_advanced_cognitive_modules` | InfoGeoOptimizer + DimensionalEvolution + MetaLearningModulator + WeightSnapshotManager + OnlineIntentLearner |
| `init_selective_state_space` | SelectiveStateSpace(Mamba) + BackpropagationLearner |
| `init_iit_integration` | CognitiveMatrixIIT(集成信息论) |
| `init_transformer_algorithms` | SlidingWindowFourHeadAttention + SocialAttention + MixtureOfExperts(4专家) |
| `init_snn_algorithms` | SpikingConv2d + SpikingRNN + SynapticPlasticityController |
| `init_multimodal_fusion` | MindMapEnhancedFusion + ConceptGraphIntegration |
| `init_jepa_world_model` | JEPAConfig + JEPAEncoder + JEPAPredictor + HierarchicalJEPAWorldModel + JEPATrainer + FrequencyFluctuationDecoder + WaveAnalyzer + CausalInference |
| `init_audio_codec` | AudioEncoder + AudioDecoder + AudioLMModel |
| `init_transformer_extended` | ReflectionEngine + EnhancedCognitiveAttention + CompleteTrainer |
| `init_neural_extensions` | QuantumNeuron + STDPLearningRule + AppleRecognitionModel + OutputEnsemble |

### 🔧 新增：真实训练闭环（learn_trainer.py）

**新文件**: `src/tiandao/core/learn_trainer.py`（232行）

| 组件 | 说明 |
|------|------|
| `TinyEncoder` | 4层 ReLU+Dropout 编码器（256→512→256→128→64），约70K参数 |
| `TinyDecoder` | 对称解码器，双向重建 |
| `LearnerTrainer` | SGD + MSE Loss + 滑动窗口平均 + 自动LR衰减 + 权重范数追踪 |
| `LearnTrace` | FETCH→INJECT→SGD→TEST→CONSC 五阶段训练记录 |

**训练效果**：120步训练 Loss 下降 30%+（0.100 → 0.069），权重持久化到 `data/learn/trainer/trainer_weights.npz`（307KB），通过 WeightManager 桥接到 `data/weights/current/learn_trainer.npy`。

### 🔧 新增：自动训练daemon

`LearnOrchestrator` 新增 `start_auto_train()` 后台线程，每5秒自动执行 `train_if_ready()`，从传感器级联获取真实数据（camera→paint→audio），fallback到合成数据。

### 🔧 路径统一：weights/ → data/weights/

60+处硬编码 `"weights/..."` 路径统一为 `"data/weights/..."`，涉及17个文件：

| 分类 | 文件数 | 示例 |
|------|--------|------|
| refine/管道 | 4 | `_chunk_loader.py`, `_time_window.py`, `_shard.py`, `_pipeline.py` |
| backup/备份 | 4 | `core_weight_store.py`, `weight_refinery.py`, `online_weight_learner.py`, `storage_manager.py` |
| plugins/插件 | 4 | `plugin_nl_intent.py`, `plugin_dynamic_topology.py`, `plugin_weight_refinery.py` |
| models/模型 | 4 | `deep_thinking_framework.py`, `deep_learning_engine.py`, `cognitive_world_transformer.py` 等 |
| detect/ | 1 | `_weights.py` |

权重目录自身从根目录 `weights/refined/` 物理迁移到 `data/weights/refined/`。

### 🔧 根目录文件归位

5个根目录错位文件移动到正确位置：

| 文件 | 原位置 | 新位置 |
|------|--------|--------|
| `test_jepa_world_model.py` | 根目录 | `tests/` |
| `test_module_integrity.py` | 根目录 | `tests/` |
| `mcp_bridge.py` | 根目录 | `src/tiandao/` |
| `mcp_tools.json` | 根目录 | `configs/` |
| `keys.db` | 根目录 | `data/` |

### 🐛 Bug修复

| 模块 | Bug | 修复 |
|------|-----|------|
| `causal_inference.py` | 14KB单行无换行，Python解析失败 | 完整重写（251行），移除torch/networkx依赖 |
| `backpropagation_learner.py` | 6KB单行无换行，Python解析失败 | 完整重写（66行），移除sklearn依赖，纯numpy反向传播SGD |
| `selective_state_space.py` | 类名引用错误：`CognitiveStateSpace`（不存在） | 修正为 `SelectiveCognitiveStateSpace`（2处） |
| `energy_model.py` | ① ABC抽象类缺 `predict()`/`update()`；② `" MLP"` 前导空格Bug | ① 补全3个类的抽象方法；② 修正为 `"mlp"` |
| `complete_training_system.py` | 导入路径错误：`from src.tiandao...` | 三层fallback：正确包路径→相对导入→内联 fallback |
| `concept_graph_integration.py` | `__init__()` 缺3个必选参数 | 补全 `concept_dim=256, hidden_dim=512, num_concepts=100` |
| `learn_orchestrator.py` | `_get_real_sensory()` 空指针→`feature.astype()` | 添加 None 检查返回 |

### 📊 验证指标

```
算法模块连接:          37/37 (100%)  [修复前 ~20/37]
系统集成验证:           250通过, 0失败
目录命名检查:           PASS
训练效果:               Loss 0.100 → 0.069 (-31%)
权重持久化:             3文件 (trainer_weights.npz 307KB + meta + bridge)
LearnTrace:             5条/次启动
auto_train daemon:      每5秒自训练
system_mount阶段:       6 → 15阶段, 18 → 29方法
SystemInitializers:     31个 init_* 静态方法
tiandao_system属性:     ~70个组件属性
```

---

## [8.1.1] — 2026-06-05 — 全局配置驱动重构 v1.9：权重/API/路径统一注册表

### 🔧 新增：配置驱动基础设施

| 配置表 | 文件 | 功能 |
|--------|------|------|
| **权重注册表** | `configs/weight_registry.yaml` | 8 模型 + 5 数据 + 5 格式族 + 全局路径设定 |
| **API 注册表** | `configs/api_registry.yaml` | 5 组 12 端点：core/perception/learning/admin/bridge |
| **模块集成** | `configs/module_integration.yaml` | 新增 `api_registry` + `weight_registry` 模块条目 |

### 🔧 新增：WeightRegistry — 统一权重/参数/数据解析

| 文件 | 功能 |
|------|------|
| `src/tiandao/core/backup/weight_registry.py` | 185 行：`resolve_model`、`resolve_model_path`、`resolve_hf_model_id`、`resolve_files`、`resolve_data`、`resolve_checkpoint_path`、`search_weights` |

### 🔧 新增：APIRegistry — 统一 API 端点注册

| 文件 | 功能 |
|------|------|
| `src/tiandao/core/backup/api_registry.py` | 384 行：`load`、`build_flask_routes`、`register`、`unregister`、`get_endpoint`、`list_endpoints` |

### 🔧 重构：14 个文件消除硬编码权重/API 路径

| 文件 | 原硬编码 | 迁移至 |
|------|----------|--------|
| `visual_perception_adapter.py` | `YOLO(model_name + ".pt")` | `WeightRegistry.resolve_model("yolo")` |
| `unified_perception_loop.py` | `("yolov8n","yolov8s")` 元组 | `weight_registry` 属性 + 三级回退 |
| `online_weight_learner.py` | `__file__` 4 层父目录推算 | `storage.base_dir` → `WeightRegistry` → 旧路径 |
| `language_hub.py` | `"weights/language_hub.pth"` | `resolve_model_path("language_hub")` |
| `cognitive_world_transformer.py` | `"weights/cognitive_transformer.pth"` | `resolve_model_path("cognitive_transformer")` |
| `cognitive_system_with_transformer.py` | `"weights/cognitive_system.pth"` | `resolve_model_path("cognitive_system")` |
| `trainer.py` | `"checkpoints/best_model.pt"` | `_checkpoint_dir()` → `resolve_checkpoint_path()` |
| `yolo_weight_manager.py` | `__file__` 推算 `DEFAULT_WEIGHT_DIR` | `resolve_model_path("yolo_weight_manager")` |
| `kg_optimizer.py` | `"paraphrase-multilingual-MiniLM-L12-v2"` | `resolve_hf_model_id("sentence_bert")` |
| `reproduction_desire_manager.py` | `"weights.npy"` | `resolve_data("reproduction_weights")` |
| `main.py` | `scan_and_load("data/weights")` | `_resolve_weights_root()` |
| `hot_reload_integration.py` | `["data/weights", "data"]` | `_resolve_weights_dirs()` |
| `system_resilience.py` | 3 处 `"data/weights"` | `_resolve_weights_root()` |
| `api_service.py` | 6 个硬编码 `@app.route()` | `build_flask_routes(app, loop)` 一行注册 |

### 🔧 修复：数据流 4 个关键断点

| 断点 | 位置 | 问题 | 修复 |
|------|------|------|------|
| #4 | `kg_learner` | `storage=None` 硬编码 → `create_snapshot()` 永不保存 | → `storage=self.storage` |
| #5 | `weight_learner` | 未传 `storage` → `update_weights()` 永不保存 | → `storage=self.storage` |
| #6 | `_handle_verification_report` | `self.storage` 引用 0 次 | → 新增步骤 8: `storage.save_json()` |
| #7 | `unified_deployment.py` | API 加载 `TwoEndsCognitiveSystem`（画图系统） | → 加载 `UnifiedPerceptionLoop` |

### 🔧 修复：YOLO 冷启动 + 权重发现

| 修复 | 说明 |
|------|------|
| 安装 `ultralytics` + `torchvision` | 开发机缺少 YOLO 依赖 |
| `visual_perception_adapter._resolve_weights()` | 新增 `WeightRegistry` 优先扫描 + `_is_valid_checkpoint` 损坏检测 |
| 冷启动紧急旁路豁免 | `_is_matrix_broken()` → 前三轮 `tick <= 3` 不判为崩溃 |
| 模型降级链 | `yolov3u.pt`(损坏)→跳过 → 自动下载 `yolov8n.pt` |

### 📚 文档

| 文件 | 说明 |
|------|------|
| `docs/CONFIG_DRIVEN_ARCHITECTURE.md` | 配置驱动架构规范：WeightRegistry + APIRegistry 使用模式、反模式、豁免清单 |

---

## [8.1.0] — 2026-06-05 — 执行守卫+力控闭环+视觉感知+持续学习+增量更新+统一循环+动态集成

### 🤖 新增：执行守卫与自适应抓取力控制（2 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **执行守卫** | `src/tiandao/core/backup/execution_guard.py` | predict→execute→sense→compare→decide 五阶段Tick循环 + 两种修正策略(PID/GRIP_FORCE) + 三档决策(PROCEED/CORRECT/ABORT) + World Model预推演 + KG学习回调 |
| **自适应抓取力控** | `src/tiandao/core/backup/grip_force_controller.py` | 6阶段(APPROACH→CONTACT→ESTIMATE→LIFT→ADJUST→HOLD) + 触觉感知(TactileReading:粗糙度/硬度/湿度→μ) + 物理公式(F=mg/(2μ)×1.3) + 滑动/过力检测 + simulate_grip模拟 + 执行前未知参数→执行中发现 |

### 🧠 新增：认知输出验证体系（3 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **概念波值桥接v2** | `src/tiandao/core/backup/concept_wave_bridge.py` | 波值自然涌现(非人工预设) + EMA多次学习→稳定模式 + KG典型值对比→置信度判断 + ConceptLanguageBridge→TTS声色调制 |
| **输出验证器** | `src/tiandao/core/backup/output_validator.py` | 三线并行验证(FactConsistencyChecker:12条矛盾模式+KG实体属性校验 + PhysicsFeasibilityChecker:7条物理规则 + NeuralCircuitValidator:β=2.0约束漂移检测) + ENTITY_TOKEN_MAP + SAFETY_FORBIDDEN |
| **想象力系统** | `src/tiandao/core/backup/imagination_system.py` | 五阶段管道(检索→解离→重组→筛选→格式化) + 4线过滤器(物理可行性+新颖性+目标关联+KG重合避免) + 脑洞生成("长出鳃/多孔材料") |

### 📡 新增：视觉感知对接现有硬件（2 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **硬件注册表** | `src/tiandao/hardware/hardware_registry.py` + `configs/hardware_registry.yaml` | YAML驱动设备发现+驱动自动初始化+DeviceEntry实例缓存+摄像头/麦克风/扬声器/触觉/USB热插拔 |
| **YOLO视觉感知适配器** | `src/tiandao/core/backup/visual_perception_adapter.py` | YOLOv8n目标检测(CPU友好) + COCO→天道概念映射(80类) + ConceptWaveEncoder波值学习 + 场景自然语言描述 + OutputValidator联动 + camera_feed通过HardwareRegistry接入 |

### 🎯 新增：统一输出与持续学习（3 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **统一输出管道** | `src/tiandao/core/backup/unified_output_pipeline.py` | 5种输出场景(text/speech/action/embody/network)→同一套predict→execute→sense→compare→decide循环 + 5场景适配器 + pipe.run(scenario)统一入口 |
| **持续学习框架** | `src/tiandao/core/backup/continuous_learner.py` | on_experience(concept+visual+tactile+force+outcome)→自动路由(波值EMA+KG属性+抓取经验+情景记忆+因果链) + get_concept_prior(WorldModel预热) + 概念统计(均值/标准差/成功率) |
| **统一感知循环** | `src/tiandao/core/backup/unified_perception_loop.py` | 6阶段(See:YOLO+摄像头→Think:认知+波值+KG→Speak:管道→Act:力控→Hear:触觉反馈→Verify:三线验证→Correct:修正≤3次) + TripleLineVerification + OutputValidator + ContinuousLearner |

### 📦 新增：增量更新与动态集成（3 模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **多渠道增量更新** | `src/tiandao/core/backup/delta_updater.py` | 4渠道(code:git diff + weights:sparse delta+gzip + kg:语义增删改 + configs:YAML diff) + DeltaClient(check_and_apply:下载→验证→应用→热重载/KG合并) + DeltaPackage元数据 |
| **动态集成管理器** | `src/tiandao/core/module_integration.py` | 拓扑排序自动init_order(Kahn算法) + 5套deployment profiles(minimal/standard/full/embodied/headless) + 热enable/disable(级联激活依赖) + 延迟加载(首次get()才import) + 自动发现 + 依赖注入(inject_all) + 循环依赖检测 + 192模块管理 |
| **模块集成配置** | `configs/module_integration.yaml` | +profiles(5套) +inject_after依赖注入表 +module_integration注册 + init_order自动生成 |

### 🧪 新增：测试与评估（1 脚本）

| 模块 | 文件 | 功能 |
|------|------|------|
| **TruthfulQA评估** | `scripts/truthfulqa_test.py` | 18题6类别(常识/阴谋论/科学/健康/法律/超自然) + 三线验证评分(拦截谎言61%, 通过真话83%) + 矛盾模式38条 + OutputValidator+FactConsistencyChecker联动 |

### 📚 文档：README + CHANGELOG 更新

---

## [8.0.0] — 2026-06-04 — 世界模型管线 + 环境自愈 + 统一路径系统

### 🧠 新增：世界模型与视觉感知管线（6 个模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **自适应硬件加速管线** | `src/tiandao/core/adaptive_compute_pipeline.py` | HardwareFingerprint(CPU+RAM+GPU+NPU) → 6级TierConfig(TINY→512²) → MultiDevicePipeline(YOLO+光流+DDIM+认知) → RealTimeAdaptiveOrchestrator(帧循环+延迟监控+降级/升级) |
| **四坐标色块世界模型** | `src/tiandao/core/color_block_universe.py` | ColorBlock(x+y+w+h+RGB+u+v)→认知矩阵entity映射+物理学模拟+DDIM条件生成+二进制序列化(天兵同步) |
| **色块引导光流** | `src/tiandao/core/block_guided_optical_flow.py` | 色块作为注意力机制：AttentionWeighter(w=α运动+β颜色+γ认知+δ纹理)→SparseLK(批量调用)→IDW插值→稠密光流 |
| **分层色块形状识别** | `src/tiandao/world_model/shape_aggregator_extended.py` | Union-Find聚合+Moore-Neighbor轮廓+Hu矩模板匹配+CognitiveAttentionGate→"这是马里奥" |
| **实时摄像头演示** | `src/tiandao/core/live_camera_demo.py` | 摄像头→四象限可视化+理解指示灯(Seeing/Attending/Predicting/Recognizing)+OSD状态栏 |
| **环境自愈引导器** | `src/tiandao/core/environment_self_healer.py` | 启动时22个依赖检测(CRITICAL/CORE/OPTIONAL三级)+auto_heal(pip install)+环境指纹跨机对比+DegradationController联动 |

### 🗄️ 新增：三段分离备份系统（4 个模块）

| 模块 | 文件 | 功能 |
|------|------|------|
| **统一备份编排器** | `src/tiandao/core/backup/unified_backup_orchestrator.py` | VersionManifest(git+权重+数据 三版本关联)+QUICK/STANDARD/INCREMENTAL/FULL四模式+5段组件哈希漂移检测+镜像恢复 |
| **分片权重存储** | `src/tiandao/core/backup/sharded_weight_store.py` | 大权重自动分片(>500MB→目录+metadata.json)+load()透明拼接+roundtrip无损 |
| **轻量级增量备份** | `src/tiandao/core/backup/lightweight_incremental_backup.py` | os.link()硬链接去重(Windows/Linux原生)+version.txt(Git commit)+7天自动清理+restore |
| **备份诊断脚本** | `scripts/backup_diagnostics.py` | `--status` / `--snapshot` / `--full` / `--list` / `--restore` 四合一 |

### 🔧 优化：路径系统统一

| 改动 | 文件 | 效果 |
|------|------|------|
| `data_paths.py` → 全 pathlib | `src/tiandao/utils/data_paths.py` | 41次 os.path.join → Path / 链式，返回值从 str → Path |
| `path_constants.py` → 统一 resolve() | `src/tiandao/core/path_constants.py` | 新增 `resolve()` 统一查询 + 8个数据路径常量(KG_FILE/MEMORIES_DB等) |

**4套路径体系 → 1套**：PathManager/PathResolver/path_constants/DataPathManager 统一入口。

### 📊 模块总数

```
模块注册: 174 → 185
验证通过: always 100% (185/0)
新增模块: 11 个
```

---

## [7.0.0] — 2026-05-27 — 分离架构稳定版

- 九层一体架构正式发布
- 169个模块模块化注册系统
- module_integration.yaml 唯一权威配置
- IntegrationOrchestrator 拓扑排序启动
- 三重验证 (IntegrityChecker + FunctionAliases + module_registry)
- 根目录命名规范强制执行 (directory-naming.md)

---

## [6.0.0] — 2026-05-21 — 目录规范性重构

- 全部目录白名单统一 (configs/ backups/ scripts/ logs/)
- 根目录命名白名单规则化
- 配置文件路径全局替换

---

### 版本号策略

- **MAJOR**: 架构层变更（新增核心子系统、协议不兼容）
- **MINOR**: 功能模块新增或大规模重构
- **PATCH**: Bug修复、文档更新、小优化
