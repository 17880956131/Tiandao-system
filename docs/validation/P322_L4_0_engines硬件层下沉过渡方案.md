# P322 L4_0_engines硬件层下沉过渡方案

> **状态**：进行中（过渡层已就位，大规模子目录下沉为分阶段长期工程）
> 专项文档编号：P322
> 创建日期：2026-09-16
> 状态：过渡方案已实施；capabilities.py 已是兼容壳；sensors/compute/device/unified 子目录实体下沉待分阶段执行
> 关联：P321（系统侧与模型侧职责划分）

## 一、背景

P321分析发现L4_0_engines（模型侧引擎层）下存在大量系统侧功能，特别是：
- `L4_0_engines/hardware/`：64个文件，包含硬件能力检测、传感器池、预处理、计算编排等
- `L4_0_engines/perception/`：已下沉到L3_0_base/perception（P321已完成）

## 二、现状分析

### 2.1 L4_0_engines/hardware 内容

| 子目录 | 文件数 | 功能 | 应归属层 |
|--------|--------|------|---------|
| capabilities.py | 1 | 硬件能力检测 | L3_0_base/hardware |
| compute/ | 7 | 计算抽象、后端、编排器 | L3_0_base/hardware |
| device/ | 2 | 设备管理器 | L0_0_adapters/hardware |
| sensors/ | 20+ | 传感器采集、预处理、训练桥接 | L3_0_base/perception |
| unified/ | 3 | 统一硬件池 | L3_0_base/hardware |
| aware/ | 2 | 感知编码器 | L4_1_models（模型侧） |
| neuromorphic/ | 4 | 神经形态后端 | L4_1_models（模型侧） |
| snn/ | 2 | 脉冲神经网络 | L4_1_models（模型侧） |

### 2.2 引用情况

- 全项目共 **171处** 引用 `L4_0_engines.hardware`
- 主要引用方：
  - `scripts/start.py`：2处（统一硬件池）
  - `tests/`：大量测试（传感器池、预处理、训练桥接）
  - `scripts/training_chain_audit.py`：2处

## 三、风险评估

### 3.1 大规模移动的风险

1. **引用断裂风险**：171处引用，如果移动后忘记更新路径，会导致大量导入错误
2. **拆分事故历史**：项目之前有过因拆分未对齐配置导致功能丧失的事故
3. **测试覆盖不足**：很多模块可能没有完整测试
4. **循环依赖风险**：移动后可能产生新的循环依赖

### 3.2 决策：采用过渡方案，不立即移动

**原则**：
- 不破坏现有功能
- 新代码使用正确路径
- 逐步迁移，每步验证
- 最终完成全部下沉

## 四、已实施的过渡方案

### 4.1 L3_0_base/hardware 重导出层

已在 `src/common/L3_0_base/hardware/__init__.py` 中添加：
- P319存储组件直接从本层导入
- L4_0_engines/hardware 的主要组件通过try-except重导出
- 新代码请使用 `from common.L3_0_base.hardware import ...`

### 4.2 导入兼容

| 旧路径（继续可用） | 新路径（推荐） |
|------------------|---------------|
| `from L4_0_engines.hardware import X` | `from L3_0_base.hardware import X` |
| `from L4_0_engines.hardware.sensors.pool import Y` | `from L3_0_base.perception import Y` |

## 五、后续清理计划（按优先级）

### P1：感知引擎相关（已完成大部分）
- [x] 持续感知引擎下沉到 L3_0_base/perception
- [x] HAL层摄像头接口补全
- [x] HAL层音频接口补全
- [x] HAL层传感器接口补全
- [x] 多模态持续感知（视觉+音频）实现
- [x] 实际多模态感知测试通过

### P2：硬件能力与计算编排
- [ ] `capabilities.py` 下沉到 L3_0_base/hardware
- [ ] `compute/orchestrator.py` 下沉到 L3_0_base/hardware
- [ ] `device/manager.py` 下沉到 L0_0_adapters/hardware
- [ ] 更新所有引用路径
- [ ] 运行架构审查工具验证

### P3：传感器池与预处理
- [ ] `sensors/pool/` 下沉到 L3_0_base/perception
- [ ] `sensors/preprocessing/` 下沉到 L3_0_base/preprocessing
- [ ] `sensors/training_bridge.py` 保留在模型侧（桥接层）
- [ ] 更新测试文件引用
- [ ] 运行传感器池集成测试

### P4：统一硬件池
- [ ] `unified/hardware/pool.py` 下沉到 L3_0_base/hardware
- [ ] 更新 scripts/start.py 引用
- [ ] 验证系统启动正常

## 六、规则约束（P145铁律）

1. **禁止独立模块**：所有系统侧功能必须通过核心扩展点接入
2. **禁止训练孤岛**：所有训练必须通过 WholeBrainTrainingEngine
3. **禁止独立验证脚本**：验证必须通过核心测试框架
4. **单文件≤1000行**：每个文件不超过1000行
5. **每行≤100字符**：每行不超过100字符

## 七、完成标准

- [ ] 所有系统侧功能都在 L0_0_adapters 或 L3_0_base
- [ ] L4_0_engines 下只剩模型侧功能（认知/推理/训练）
- [ ] 所有引用路径更新完成
- [ ] 架构审查无新增 WARNING
- [ ] 全部测试通过

---

**记录人**：AI Agent
**最后更新**：2026-09-16

---

## 八、2026-09-18 实测核查记录

**核查方式**：只读探查 src/common/L4_0_engines/hardware/ 与 src/common/L3_0_base/hardware/ 现状。

| 项 | 文档预期 | 实测结果 | 判定 |
|----|---------|---------|------|
| L4/hardware 文件数 | 64 | 8 个 .py + 9 子目录（aware/compute/core/device/encode/neuromorphic/sensors/snn/unified） | 已大幅瘦身 |
| capabilities.py | 下沉 L3 | L4 版仅 543B，已是 rom common.L3_0_base.capabilities import ... 兼容壳；主实现 27KB 在 L3_0_base/hardware/capabilities.py | ✅ 实质完成 |
| L3_0_base/hardware/__init__.py | 重导出层 | 已就位（P319 组件直接导入 + L4 组件 try-except 重导出） | ✅ 完成 |
| L3_0_base/perception/ | sensors 下沉目标 | 已有 always_on_perception_engine.py、perception_cognitive_bridge.py（P321 已下沉感知引擎） | ✅ 部分完成 |
| sensors/ compute/ device/ unified/ 子目录 | 实体下沉 | 仍在 L4/hardware 下，171 处引用未切 | ⏳ 分阶段工程 |
| 剩余 7 个 .py 归属 | — | adaptive_training_orchestrator/auto_scaling/whole_brain_adaptive_trainer/whole_brain_auto_scaling/weight_migrator 均为 P121/P134 模型侧训练机制（按 P322 分类本就该留模型侧）；compute_abstraction.py 属 P120 CAL | 模型侧保留合理 |

**本次不做的事**：sensors/compute/device/unified 子目录的实体移动涉及 171 处引用，文档自评为高风险（引用断裂、拆分事故历史）。过渡方案设计上即保留旧路径可用、新代码用新路径，故按 P145 谨慎原则不在本会话贸然移动，保持分阶段推进。

