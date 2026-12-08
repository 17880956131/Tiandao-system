# 天道系统代码治理方案

> 生成时间：2026-06-26  
> 最后更新：2026-06-29  
> 基于 engines 合并完成后的全量代码扫描  
> 本文档是代码治理的标准化执行方案，所有后续优化按此执行

---

## 一、当前状态

### 1.1 已完成项

| 任务 | 状态 | 说明 |
|------|:----:|------|
| engines 目录合并 | ✅ | 175 子目录 → 22 功能域 |
| 六目录英文语义名映射 | ✅ | data→definitions, external→adapters, utils→toolkit, base→foundation, modules→engines, app→runtime |
| src 目录纯代码化 | ✅ | src/resources、src/logs、src/data、src/backups 等运行时产物全部清理 |
| 循环依赖 | ✅ | 0 处 |
| 语法错误 | ✅ | 0 处 |
| 单向依赖违规 | ✅ | 66 处 → 0 处（2026-06-29 修复完毕） |
| core_legacy 清理 | ✅ | 12 文件迁移到 core/，旧目录删除（2026-06-29） |
| MemorySystem 重复 | ✅ | 4 处 → 0 处（2026-06-29 修复：断裂 import 路径 + 同名歧义消除 + 降级空壳升级） |
| ToolRegistry 重复 | ✅ | 已正确使用继承模式（基类 BaseToolRegistry 在 foundation） |
| 纯惰性延迟导入 | ✅ | 141 处 → 0 处（2026-06-29 清理：9 处无保护导入加 try/except，其余已在之前会话修复） |
| BaseModule 统一化 | ✅ | 115 个类继承 BaseModule（2026-06-29 完成） |

### 1.2 待处理项总览

| 类别 | 数量 | 严重程度 |
|------|------|:--------:|
| 重复类型定义（枚举/dataclass） | 41 组 | 🟢 低 |
| ArchitectureRenderer 重复 | 4 处 | 🟢 低 |
| ConfigLoader 重复 | 3 处 | 🟢 低 |
| CognitiveCore 重复 | 4 处 | 🟢 低 |
| ColorBlock 重复 | 4 处 | 🟢 低 |

---

## 二、延迟导入分析

### 2.1 分类统计

| 分类 | 数量 | 占比 | 处理策略 |
|------|------|------|----------|
| 容错型（try/except 包裹） | 537 处 | 64.1% | ✅ 保留，合理设计 |
| 纯惰性型（无 try/except） | ~~141 处~~ → 0 处 | ~~16.8%~~ | ✅ 已全部清理 |
| 其他情况 | 160 处 | 19.1% | 需进一步分析 |

### 2.2 结论

838 处延迟导入中，**大部分（64%）是合理的容错设计**——模块在 try/except 中尝试导入，失败时使用默认值或降级方案。这种模式不应修改。

~~真正需要清理的约 141 处纯惰性导入（64 个文件）~~ **已于 2026-06-29 全部清理完毕**。剩余延迟导入均为合法的容错式设计。

---

## 三、单向依赖合规性

### 3.1 违规分布

| 违规方向 | 原数量 | 现数量 | 说明 |
|----------|:------:|:------:|------|
| L3 foundation → L4 engines | ~~26 处~~ | 0 处 | ✅ 已修复 |
| L4 engines → L5 runtime | ~~25 处~~ | 0 处 | ✅ 已修复 |
| L2 toolkit → L4 engines | ~~9 处~~ | 0 处 | ✅ 已修复 |
| L0/1 → L4 engines | ~~3 处~~ | 0 处 | ✅ 已修复 |

### 3.2 验证

2026-06-29 验证结果：
- foundation → engines：零违规
- engines → runtime：零违规
- toolkit → engines：零违规

---

## 四、重复实现分析

### 4.1 高价值重复

| 类名 | 原数量 | 现数量 | 状态 | 说明 |
|------|:------:|:------:|:----:|------|
| `MemorySystem` | 5 次 | 1 处（主实现） | ✅ | 1 处继承 BaseMemorySystem，1 处重命名为 QuantumMemorySystem，1 处接口适配器修复路径，1 处降级空壳升级 |
| `ToolRegistry` | 4 次 | 1 处（基类） | ✅ | 已正确使用继承模式 |

### 4.2 低价值重复（0 方法枚举/数据类）

41 组类名重复但均为无方法的枚举或数据类（如 `TaskType`、`SystemState` 等），属于重复类型定义，可统一到 `definitions/`。

---

## 五、执行计划

### 已完成任务

| 优先级 | 任务 | 完成日期 | 说明 |
|:------:|------|:--------:|------|
| 🔴 P0 | 修复 foundation → engines 反向依赖 | 2026-06-29 | 26 处 → 0 |
| 🔴 P0 | 修复 engines → runtime 反向依赖 | 2026-06-29 | 25 处 → 0 |
| 🟡 P0 | 修复 toolkit → engines 反向依赖 | 2026-06-29 | 9 处 → 0 |
| 🟡 P1 | MemorySystem 重复合并 | 2026-06-29 | 4 处修复（断裂路径+同名歧义+降级升级） |
| 🟢 P2 | 纯惰性延迟导入清理 | 2026-06-29 | 141 处 → 0 |
| 🟢 P2 | core_legacy 清理 | 2026-06-29 | 12 文件迁移+删除 |

### 待执行任务

| 优先级 | 任务 | 预估工作量 | 收益 |
|:------:|------|:----------:|------|
| 🟢 P3 | 统一 41 组枚举类型到 definitions | 中 | 类型统一 |
| 🟢 P3 | ArchitectureRenderer 4 处合并 | 小 | 消除重复 |
| 🟢 P3 | ConfigLoader 3 处统一 | 小 | 消除重复 |
| 🟢 P3 | CognitiveCore 4 处提炼 | 中 | 消除重复 |
| 🟢 P3 | ColorBlock 4 处统一 | 小 | 数据结构统一 |

---

## 六、门禁机制

以下自动化检查已配置，确保治理成果持续保持：

1. **import 检查脚本** `scripts/architecture_audit.py`：扫描所有 import，验证单向依赖规则
2. **循环依赖检测** `scripts/detect_circular_deps.py`：Tarjan SCC 算法检测所有循环引用
3. **重复实现检测** `scripts/architecture_audit.py`：类名 + 方法签名相似度检测
4. **pre-commit hook** `.pre-commit-config.yaml`：每次提交前自动运行 import 检查

---

## 七、相关文档

- `PROJECT_FOLDER_STRUCTURE.md` — 五层金字塔目录规范与单向依赖规则
- `ENGINES_MERGE_PLAN.md` — engines 层合并方案（已完成）
- `NEXT_TASK.md` — 骨架理顺五阶段任务
- `CHANGELOG.md` — 完整版本迭代记录
