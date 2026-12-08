# Tiandao-system 死代码/废弃代码审计报告

**审计日期**: 2026-07-27  
**审计范围**: scripts/, tests/, examples/, docs/invalid/, src/ 及项目根目录

---

## 一、总体概览

| 类别 | 数量 | 风险等级 | 说明 |
|------|------|----------|------|
| scripts/ 下划线前缀脚本 | 125个 | 🔴 高 | 疑似临时/调试/一次性脚本 |
| scripts/archive/ 归档文件 | 151个 | 🟡 中 | 已归档但未删除的历史脚本 |
| tests/ 下划线前缀文件 | 22个 | 🔴 高 | 测试目录中的临时调试文件 |
| examples/ 示例文件 | 61个 | 🟡 中 | 大量示例，部分可能已过时 |
| docs/invalid/ 无效文档 | 3个 | 🟢 低 | 废弃的Sphinx文档配置 |
| src/ 空 __init__.py | 1184个 | 🟡 中 | 大量空的包初始化文件 |
| 根目录临时Python文件 | 8个 | 🔴 高 | 散落在根目录的调试脚本 |
| 根目录txt/log临时文件 | 17个 | 🟡 中 | 训练日志、调试输出等 |

---

## 二、scripts/ 目录详细分析

### 2.1 脚本分类统计

| 类别 | 数量 | 总大小 | 说明 |
|------|------|--------|------|
| 测试脚本 | 142个 | 1229.2KB | 各类e2e、集成、单元测试脚本 |
| 审计/检查脚本 | 101个 | 509.9KB | 代码扫描、健康检查、验证脚本 |
| 修复/迁移脚本 | 42个 | 214.8KB | 导入修复、路径迁移、数据迁移 |
| 重构/清理脚本 | 37个 | 241.3KB | 目录重构、命名调整、清理 |
| 启动/安装脚本 | 13个 | 168.7KB | 系统启动、依赖安装 |
| 训练/学习脚本 | 12个 | 183.6KB | 模型训练、自学习相关 |
| 演示/性能测试 | 7个 | 68.4KB | Demo和性能基准测试 |
| 批量/迭代修复 | 7个 | 53.5KB | batch41系列迭代修复 |
| 临时/调试脚本 | 2个 | 10.2KB | tmp/debug/quick开头 |
| 其他 | 90个 | 998.3KB | 未分类的杂项脚本 |

### 2.2 🔴 高风险：下划线前缀脚本（125个）

这些脚本以 `_` 开头，按惯例表示**临时/内部/调试**用途，大概率是开发过程中遗留的。

**典型代表**：

| 文件名 | 分类 | 大小 | 用途判断 |
|--------|------|------|----------|
| `_batch41_round2_fixes.py` ~ `_batch41_round12.py` | 批量/迭代修复 | 4-12KB | 第41批迭代修复，共12轮，**一次性修复脚本** |
| `_fix_*.py` (约15个) | 修复/迁移 | 2-10KB | 各类导入、路径、配置修复，**一次性修复脚本** |
| `_scan_*.py` (约15个) | 审计/检查 | 2-10KB | 各类引用扫描、空目录扫描 |
| `_check_*.py` (约10个) | 审计/检查 | 1-8KB | 配置检查、权重检查、YAML检查 |
| `_analyze_*.py` (约12个) | 审计/检查 | 2-9KB | 重复代码分析、路径分析、使用分析 |
| `_test_*.py` (约8个) | 测试脚本 | 2-10KB | 临时测试脚本 |
| `_tmp_*.py` / `_quick_*.py` | 临时/调试 | 1-5KB | **明确的临时文件** |
| `_smoke_train.py` | 测试脚本 | - | 冒烟训练测试 |
| `_deep_scan.py` / `_deep_health_check.py` | 审计/检查 | - | 深度扫描脚本 |
| `_ast_import_graph.py` | 其他 | 8.1KB | AST导入图分析 |

**batch41系列（重点关注）**：
共13个 `_batch41_*.py` 文件，是第41轮迭代修复的产物，从round2到round12，明显是**一次性迭代修复脚本**，任务完成后应删除。

### 2.3 🟡 中风险：scripts/archive/ 归档目录（151个）

此目录存放已废弃的脚本文件，虽然已归档但仍占用空间且可能造成混淆。

**归档分类统计**：
- 其他: 53个
- 审计/检查脚本: 36个
- 修复/迁移脚本: 21个
- 重构/清理脚本: 18个
- 测试脚本: 11个
- 临时/调试脚本: 6个
- 启动/安装脚本: 4个
- 训练/学习脚本: 2个

**建议**：确认这些归档文件确实不再需要后，可整体删除。

### 2.4 🟡 中风险：scripts/ 目录下的文本/日志文件（6个）

| 文件名 | 大小 | 说明 |
|--------|------|------|
| `analysis_result.txt` | 26.5KB | 分析结果输出 |
| `p32_diag_log.txt` | 40.0KB | P32诊断日志 |
| `p32_diag.txt` | 0KB | 空文件 |
| `p32_diag_output.txt` | 0KB | 空文件 |
| `_frpc_ver.txt` | 0KB | frpc版本记录（空） |
| `README.md` | 3.3KB | 脚本说明文档 |

---

## 三、tests/ 目录详细分析

### 3.1 🔴 高风险：下划线前缀文件（22个）

这些文件位于正式测试目录中，但以下划线开头，是**临时调试文件**的典型特征。

| 文件名 | 分类 | 大小 | 用途判断 |
|--------|------|------|----------|
| `_test_brain_engine.py` | 测试脚本 | 4.9KB | 脑引擎临时测试 |
| `_test_brain_engine_v2.py` | 测试脚本 | 4.5KB | 脑引擎v2临时测试 |
| `_test_brain_v2.py` | 测试脚本 | 5.4KB | 脑v2临时测试 |
| `_test_round4.py` | 测试脚本 | 9.9KB | 第4轮测试 |
| `_test_wiring_architecture.py` | 测试脚本 | 8.3KB | 接线架构测试 |
| `_test_ast_scan.py` | 测试脚本 | 1.1KB | AST扫描测试 |
| `_fix_v2.py` | 修复/迁移 | 5.9KB | **修复脚本，不应在tests目录** |
| `_fix_training_audit.py` | 修复/迁移 | 3.2KB | **训练审计修复，不应在tests目录** |
| `_debug_infer.py` | 临时/调试 | 1.3KB | **明确的调试脚本** |
| `_debug_rebuild.py` | 临时/调试 | 1.3KB | **明确的调试脚本** |
| `_check_braincore.py` ~ `_check_occipital.py` (7个) | 审计/检查 | 0.5-1.1KB | 脑区检查脚本 |
| `_check_yaml*.py` (3个) | 审计/检查 | 0.4-0.9KB | YAML检查脚本 |
| `_check_registry.py` | 审计/检查 | 1.0KB | 注册表检查 |
| `_check_final.py` | 审计/检查 | 0.9KB | 最终检查 |
| `_analyze_missing.py` | 审计/检查 | 2.5KB | 缺失模块分析 |
| `_force_rebuild.py` | 其他 | 1.1KB | 强制重建脚本 |

**关键发现**：
- `_fix_v2.py` 和 `_fix_training_audit.py` 是**修复脚本**，不应放在 `tests/` 目录下
- `_debug_infer.py` 和 `_debug_rebuild.py` 是**明确的调试脚本**
- 多个 `_check_*.py` 是审计检查脚本，不属于正式测试用例

### 3.2 正常测试文件

- 正式测试文件: 42个
- 测试子目录: `common/`, `math_validation/`, `perf/`

---

## 四、examples/ 目录分析

### 4.1 🟡 中风险：大量示例文件（61个）

示例文件总数61个，数量较多，部分可能已过时或与主功能无关。

**顶层文件（31个）**：
- `audio_engine_demo.py` - 音频引擎演示
- `client_example.py` - 客户端示例
- `cognitive_*_example.py` - 认知相关示例（多个）
- `example_*_genetic_*.py` - 遗传系统示例（多个）
- `example_knowledge_*.py` - 知识蒸馏/迁移示例
- `*_world_model_demo.py` - 世界模型演示（多个）
- `test_lifecycle_management.py` - **注意：test开头的文件在examples目录**

**子目录**：
| 目录 | 文件数 | 说明 |
|------|--------|------|
| `demos/` | 9个 | 完整演示系统 |
| `parameters/` | 5个 | 参数示例（含压缩包） |
| `skills/` | 12个 | 技能插件示例（4个技能各3文件） |
| `subproject_template/` | 2个 | 子项目模板 |
| `template/` | 2个 | 客户端模板 |

**可疑点**：
- `test_lifecycle_management.py` - test开头的文件放在examples目录，用途存疑
- 多个相似功能的demo（如世界模型就有componentized/integrated/jepa等多个版本）
- `template/` 和 `subproject_template/` 两个模板目录，可能重复

---

## 五、docs/invalid/ 目录分析

### 5.1 🟢 低风险：废弃文档配置（3个文件）

| 文件名 | 大小 | 说明 |
|--------|------|------|
| `conf.py` | 1.2KB | Sphinx配置文件 |
| `index.rst` | 0.3KB | Sphinx索引页（不完整） |
| `pyramid_optimization_plan.sh` | 3.5KB | 金字塔优化计划shell脚本 |

**分析**：
- `conf.py` 和 `index.rst` 是一套**未完成的Sphinx文档配置**，放在invalid目录表示已废弃
- `pyramid_optimization_plan.sh` 是shell脚本，放在docs目录下不太合理

**建议**：确认不再需要后可整体删除此目录。

---

## 六、src/ 目录分析

### 6.1 🟡 中风险：空的 __init__.py（1184个）

项目中有 **1184个空的 `__init__.py`** 文件，占所有 `__init__.py` 的约69%（总共1721个）。

**典型空包示例**：
- `src/__init__.py` - 只有注释
- `src/common/L0_0_adapters/__init__.py` - 空文件
- `src/common/L1_0_definitions/types/*/` 下大量空 `__init__.py`
- 各层级的类型定义目录几乎全是空包

**说明**：
- 在Python中，`__init__.py` 的作用是标识目录为Python包
- 空的 `__init__.py` 本身不是"死代码"，但**大量空包可能意味着**：
  - 过度设计的目录结构
  - 很多目录只有结构没有实际代码
  - 为了架构而架构，实际内容未填充

**建议**：
- Python 3.3+ 支持隐式命名空间包，空的 `__init__.py` 可考虑移除
- 或者审查哪些目录确实需要作为包存在，清理无用的层级

### 6.2 ⚠️ 未被引用模块分析（基于静态扫描）

通过AST静态导入扫描，在2360个模块中发现**1094个可能未被引用的模块**。

> ⚠️ **重要说明**：此分析基于静态导入扫描，可能存在大量误报。
> 原因：项目大量使用**动态导入**（通过配置文件、注册表、动态加载等），
> 这些不会被静态扫描检测到。

**前30个可能未引用的模块示例**：
```
common.L0_0_adapters.external.import_hook
common.L0_0_adapters.external.numpy_adapter
common.L0_0_adapters.external.torch_adapter
common.L0_0_adapters.hardware.audio
common.L0_0_adapters.hardware.backend.variants.adb
common.L0_0_adapters.hardware.backend.variants.hdc
common.L0_0_adapters.hardware.backend.variants.ios
common.L0_0_adapters.hardware.backend.variants.physical
common.L0_0_adapters.hardware.backend.variants.simulated
common.L0_0_adapters.hardware.device_factory
common.L0_0_adapters.hardware.network
common.L0_0_adapters.hardware.registry
common.L0_0_adapters.hardware.sensor
common.L1_0_definitions.config.dimension_loader
common.L1_0_definitions.config_root
common.L1_0_definitions.types.cognitive.emotion_types
common.L1_0_definitions.types.infra.monitoring_types
common.L1_0_definitions.types.markov_types
common.L1_0_definitions.types.modeling.pde_engine_types
common.L1_0_definitions.types.modeling.transformer.four_head_attention_types
common.L1_0_definitions.types.modeling.transformer.intent_attention_types
common.L1_0_definitions.types.module_registry.scanner_types
common.L1_0_definitions.types.neural_types
common.L1_0_definitions.types.output.output_types
common.L1_0_definitions.types.planner_types
common.L1_0_definitions.types.research.liquid._neuron
common.L1_0_definitions.types.research.liquid._topology
common.L1_0_definitions.types.router.protocol_types
common.L1_0_definitions.types.sensory.multimodal_types
common.L1_0_definitions.types.stc.standards.interface_definition
```

**建议**：
- 需要结合运行时分析或动态导入追踪来确认哪些模块真的未使用
- 可以先从类型定义模块（types目录下）开始审查，很多可能是预留但未使用的

---

## 七、项目根目录临时文件

### 7.1 🔴 高风险：下划线开头的Python文件（8个）

这些脚本直接散落在项目根目录，以下划线开头，是**临时调试文件**的典型特征。

| 文件名 | 分类 | 大小 | 用途判断 |
|--------|------|------|----------|
| `_debug_split.py` | 重构/清理 | 0.5KB | **中文分词调试脚本**，非常简单的测试 |
| `_quick_test_concept.py` | 测试脚本 | 0.7KB | 快速概念测试 |
| `_test_attn_distill.py` | 测试脚本 | 4.9KB | 注意力蒸馏测试 |
| `_test_bridge_promotion.py` | 测试脚本 | 3.2KB | 桥接升级测试 |
| `_test_consciousness_adaptive.py` | 测试脚本 | 2.2KB | 意识自适应测试 |
| `_test_grad_diag2.py` | 测试脚本 | 1.4KB | 梯度诊断测试 |
| `_test_kg_evolution.py` | 测试脚本 | 8.0KB | 知识图谱演化测试 |
| `_test_multimodal_enhancement.py` | 测试脚本 | 7.9KB | 多模态增强测试 |

### 7.2 🟡 中风险：根目录txt/log文件（17个）

总计约 **600KB+** 的日志/输出文件散落在根目录：

| 文件名 | 大小 | 类型 |
|--------|------|------|
| `activation_test2.txt` | 67.3KB | 激活测试输出 |
| `activation_test.txt` | 66.4KB | 激活测试输出 |
| `activation_log.txt` | 65.9KB | 激活日志 |
| `config_train_log2.txt` | 66.8KB | 配置训练日志 |
| `config_train_log3.txt` | 63.3KB | 配置训练日志 |
| `config_train_log4.txt` | 57.6KB | 配置训练日志 |
| `config_train_log.txt` | 54.3KB | 配置训练日志 |
| `_train_grad_recheck.txt` | 24.9KB | 梯度复查 |
| `_train_grad.txt` | 18.7KB | 训练梯度 |
| `_grad_diag2.txt` | 18.5KB | 梯度诊断 |
| `test_wb_simple_out.txt` | 17.8KB | 测试输出 |
| `analysis_result.txt` | 17.1KB | 分析结果 |
| `config_validation_report_v2.txt` | 19.4KB | 配置验证报告 |
| `full_system_analysis_report.txt` | 5.7KB | 系统分析报告 |
| `comprehensive_analysis_report.txt` | 1.9KB | 综合分析报告 |
| `_train_grad_fix.txt` | 0.1KB | 梯度修复 |
| `test_wb_train_output.txt` | 0KB | 空文件 |

### 7.3 🟡 中风险：根目录数据库文件（1个）

| 文件名 | 大小 | 说明 |
|--------|------|------|
| `keys.db` | 12.0KB | 密钥数据库（根目录下的db文件位置不合理） |

---

## 八、其他发现

### 8.1 过期硬编码接线文件收纳目录

```
过期硬编码接线文件统一收纳/
├── common/
│   └── L0_0_adapters/hardware/registry.py
│   └── L1_0_definitions/types/... (多个文件)
└── MANIFEST.md
```

这是一个**中文命名的目录**，用于存放过期的硬编码接线文件。虽然已收纳但未删除。

### 8.2 logs/ 目录大量训练日志

logs/目录下有大量训练日志文件夹：
- `train_diagnosis_20260726_*/` - 多个训练诊断（同一天多个）
- `phase10_*/` - phase10的多个实验变体
- `ablation_*/` - 消融实验日志
- `refined/` - 大量精炼日志JSON（数十个）
- 还有各种零散的.log/.txt/.json文件

这些日志占用空间大，且多数是一次性实验的产物。

### 8.3 data/ 目录下的临时测试文件

| 文件 | 说明 |
|------|------|
| `data/reports/_diagnose.json` | 诊断报告（下划线前缀） |
| `data/reports/_mixed_classes_scan.json` | 混合类扫描（下划线前缀） |
| `data/sessions/_test_rb.json` | 测试会话 |
| `data/sessions/_test_sess.json` | 测试会话 |
| `data/movies/test_movie.mp4` | 测试视频 |
| `data/params/test_params.json` | 测试参数 |
| `data/states/test_results.tsv` | 测试结果 |

---

## 九、清理优先级建议

### 🔴 高优先级（建议立即清理）

1. **根目录下的8个下划线Python文件**
   - 散落在根目录，影响项目整洁
   - 明确是临时调试用

2. **根目录下的17个txt/log文件**
   - 约600KB的调试输出
   - 应移到logs/目录或直接删除

3. **tests/ 目录下的22个下划线文件**
   - 特别是 `_fix_v2.py`、`_fix_training_audit.py`（修复脚本放错地方）
   - `_debug_infer.py`、`_debug_rebuild.py`（明确的调试脚本）

4. **scripts/ 目录下的batch41系列（13个）**
   - 明确是第41批迭代修复的一次性脚本
   - 任务完成后应删除或归档

### 🟡 中优先级（建议近期清理）

5. **scripts/ 目录下的其他下划线脚本（约112个）**
   - 逐个确认是否还需要
   - 不需要的移到archive或删除

6. **scripts/archive/ 目录（151个文件）**
   - 确认归档时间超过3个月的可删除
   - 或整体压缩备份后删除

7. **data/ 目录下的下划线测试文件（4个）**
   - `_test_*.json`、`_diagnose.json` 等

8. **examples/ 目录中的重复/过时示例**
   - 审查61个示例文件的必要性
   - 合并功能相似的demo

### 🟢 低优先级（可择机处理）

9. **docs/invalid/ 目录（3个文件）**
   - 确认废弃后删除

10. **src/ 下1184个空 __init__.py**
    - 评估是否真的需要这么多层级
    - 考虑使用命名空间包替代

11. **过期硬编码接线文件统一收纳/** 目录
    - 确认无用后删除

12. **logs/ 目录下的历史训练日志**
    - 归档重要的，删除过期的

---

## 十、总结

本次审计发现了大量**临时调试文件、一次性修复脚本、废弃测试文件和历史归档文件**。保守估计可清理的文件数量：

| 类别 | 可清理数量 | 预估可释放空间 |
|------|-----------|---------------|
| 根目录临时文件 | 25个 | ~0.6MB |
| scripts/下划线脚本 | ~125个 | ~3-5MB |
| scripts/archive/ | 151个 | ~5-10MB |
| tests/临时文件 | 22个 | ~0.05MB |
| data/测试文件 | 4+个 | - |
| logs/历史日志 | 数十个 | 可能几十到几百MB |

**最核心的问题**：项目在快速迭代过程中积累了大量一次性脚本和调试文件，缺乏及时清理。建议建立定期清理机制，例如：
- 一次性脚本用完即删，或用完立即归档到archive
- 调试文件不提交到主分支
- 定期（如每月）清理过期日志和临时文件
- 根目录保持整洁，只保留项目核心文件

---

*报告生成时间: 2026-07-27*
