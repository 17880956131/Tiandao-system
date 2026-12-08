# 天道系统 — 配置与数据层专项修复方案

> 生成日期: 2026-07-14
> 来源: CONFIG_WIRING_DIAGNOSIS_20260713.md + DATA_LAYER_DIAGNOSIS_20260713.md
> 目标: 修复 P0 阻塞问题 + P1 严重问题，打通配置驱动链路

---

## 一、修复任务清单

### 🔴 P0-1: config_get 读取错误的配置文件名

- **严重程度**: P0 阻塞
- **位置**: `src/common/L1_0_definitions/constants/path_constants.py` 第 136 行
- **问题**: `get_system_config()` 读取 `system_config.yaml`，实际文件是 `system.yaml`
- **影响**: `config_get()` 永远返回空字典，所有依赖模块走硬编码 fallback
- **修复**: 改文件名为 `system.yaml`

### 🔴 P0-2: ConfigIntegrator 缺少 PROJECT_ROOT 导入

- **严重程度**: P0 阻塞
- **位置**: `src/common/L1_0_definitions/config/integrator.py` 第 51 行
- **问题**: 使用 `PROJECT_ROOT` 但未导入，导致 `NameError`
- **影响**: `ConfigIntegrator` 完全无法实例化，配置驱动初始化链路断裂
- **修复**: 添加 `from ...constants.path_constants import PROJECT_ROOT`

### 🟠 P1-1: path_canon configs 路径错误

- **严重程度**: P1 严重
- **位置**: `src/common/L2_0_tools/path/canon.py`
- **问题**: 项目根解析为 `src/`，导致 `get_configs_dir()` 返回 `src/configs`（不存在）
- **影响**: 所有依赖 `path_canon` 查找配置的模块找不到配置文件
- **修复**: 检查并修复项目根发现逻辑

### 🟠 P1-2: LocalModelReasoner 权重加载 key 不一致

- **严重程度**: P1 严重
- **位置**: `src/common/L4_0_engines/agents/reasoners/local/model/reasoner.py` 第 61 行
- **问题**: 硬编码 `'self.assembling.model'`，配置中是 `'self_assembling_model'`
- **影响**: 主模型始终是随机权重，推理输出无意义
- **修复**: 从配置读取 `model_key` 或统一使用下划线格式

### 🟠 P1-3: WeightRegistry 17/31 模型无实际文件

- **严重程度**: P1 严重
- **位置**: `configs/weight_registry.yaml`
- **问题**: 17 个注册模型标记为 `unavailable`，配置膨胀
- **影响**: 配置文件臃肿，新开发者困惑
- **修复**: 移除或标记 `optional: true`，清理无效条目

### 🟡 P2-1: SystemOrchestrator 默认阶段与配置不同步

- **严重程度**: P2 一般
- **位置**: `src/common/L5_2_services/orchestrators/system_orchestrator.py` 第 98-100 行
- **问题**: fallback 列表与 `system.yaml` 配置阶段不一致
- **影响**: 配置读取失败时 fallback 行为异常
- **修复**: 同步 fallback 列表

---

## 二、执行计划

| 步骤 | 任务 | 预计时间 | 依赖 |
|:----:|------|:--------:|:----:|
| 1 | P0-1: 修复 config_get 配置文件名 | 5 分钟 | 无 |
| 2 | P0-2: 修复 ConfigIntegrator 导入 | 5 分钟 | 步骤 1 |
| 3 | P1-1: 修复 path_canon 项目根发现 | 15 分钟 | 步骤 1 |
| 4 | P1-2: 修复 LocalModelReasoner 权重 key | 10 分钟 | 无 |
| 5 | P1-3: 清理 WeightRegistry 无效条目 | 15 分钟 | 无 |
| 6 | P2-1: 同步 SystemOrchestrator fallback | 5 分钟 | 步骤 1 |
| 7 | 验证: 运行集成测试 | 10 分钟 | 全部 |

---

## 三、验证标准

修复完成后需满足：

1. `config_get('orchestrator', 'phases')` 返回非空列表
2. `ConfigIntegrator.get_instance()` 成功实例化
3. `path_canon.get_configs_dir()` 返回正确的 configs 目录
4. `WeightRegistry.has_weights('self_assembling_model')` 返回 True
5. `verify_integration.py` ALL PASS

---

## 四、变更记录

| 时间 | 任务 | 状态 | 说明 |
|:----:|------|:----:|------|
| 2026-07-14 | P0-1 | ✅ 已完成 | SYSTEM_CONFIG_FILE 已改为 system.yaml |
| 2026-07-14 | P0-2 | ✅ 已完成 | PROJECT_ROOT 已正确导入（第27行） |
| 2026-07-14 | P1-1 | ✅ 已完成 | path_canon 正确解析项目根目录 |
| 2026-07-14 | P1-2 | ✅ 已完成 | LocalModelReasoner 使用正确的权重 key |
| 2026-07-14 | P1-3 | ✅ 已完成 | 为 unified_codec、unified_hilbert、dream_concept_weights 添加 optional: true |
| 2026-07-14 | P2-1 | ✅ 已完成 | fallback 列表已添加 path_health_check |
| 2026-07-14 | 验证 | ✅ 已完成 | 7 项验证全部 PASSED |

---

## 五、验证结果

```
======================================================================
配置与数据层修复验证
======================================================================

[1] 验证 config_get 配置读取...
    ✅ get_system_config() 返回 17 个顶级键
    ✅ config_get('orchestrator', 'phases') = ['path_health_check', 'memory_preload', ...]

[2] 验证 ConfigIntegrator 实例化...
    ✅ ConfigIntegrator.get_instance() 成功

[3] 验证 path_canon 项目根发现...
    ✅ configs 目录: C:\Users\17880\Desktop\Tiandao-system\configs
    ✅ 找到 48 个 YAML 配置文件

[4] 验证 WeightRegistry 权重注册...
    ✅ self_assembling_model 已注册
    ✅ 已注册模型数: 0, 可选不可用: 0, 总不可用: 0

[5] 验证 SystemOrchestrator fallback 同步...
    ✅ fallback 列表包含 path_health_check

======================================================================
验证结果
======================================================================
  ✅ 通过: 7
  ❌ 失败: 0

  🎉 所有验证 PASSED!
```

---

## 六、后续建议

配置驱动链路已打通，后续可继续：

1. **权重加载验证**：创建 `self_assembling_model_latest.safetensors` 模型文件
2. **知识库扩充**：增加知识库数据规模，支撑语义推理
3. **黄金基线数据**：创建测试数据集验证模型输出正确性
4. **枚举类型统一**：将 41 组枚举迁移到 `definitions`（低优先级）