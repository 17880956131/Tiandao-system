# 常量下沉与去重 — 专项任务文档

> **创建日期**：2026-07-10
> **状态**：🟢 已完成（2026-07-10）
> **关联文档**：[PROJECT_DASHBOARD.md](./PROJECT_DASHBOARD.md)、[WIRING_AB_DUAL_TRACK_OPTIMIZATION.md](../design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md)
> **灵感来源**：38个开源大模型CT扫描发现"不同模型收敛到同一套常量"——项目中同一常量被重复定义是架构债务

---

## 一、基线

| 维度 | 当前值 |
|------|--------|
| 导入健康率 | 99.7%（3643/3653，10 失败为保留字硬限制） |
| verify_integration | ALL PASSED |
| 金字塔冲突 | 0 CRITICAL |
| 常量重复热点 | PROJECT_ROOT×8, OLLAMA_URL×4, SEP×10, MEMORY_DIR×2(不一致) |

---

## 二、执行清单

### P0：修复潜在 bug + 删除旧拷贝

| # | 任务 | 文件 | 操作 |
|---|------|------|------|
| 0a | 统一 MEMORY_DIR 不一致 | `L4_0_engines/memory/cleaner.py` | `MEMORY_DIR = "data/frequency_memories"` + `ARCHIVE_DIR = "data/memory_archive"` |
| 0b | 删除 L5 旧拷贝 path_constants | `L5_0_core/path_constants.py` | 改为 re-export 桥接（4个文件引用它） |
| 0c | 修复 4 个引用 L5_0_core.path_constants 的文件 | `api_registry/utils/pipeline.py`, `module_registry/config_loader.py`, `memory/ops/preloader.py`×2 | 改为从 L1 导入 |

### P1：消除高重复常量

| # | 任务 | 操作 |
|---|------|------|
| 1a | OLLAMA_URL 提炼为 L2 单一常量 | 在 `L2_0_tools/training/teaching/ollama_verify.py` 保留定义，其他 3 处改为导入 |
| 1b | 删除 StcTaskType/TaskPriority 重复拷贝 | `types/stc/tasks/types.py` 改为 re-export `types/task_types.py` |
| 1c | 删除 ExitCode/ErrorSeverity 重复拷贝 | `types/opencli/runtime/errors.py` 改为 re-export `types/opencli/runtime/types.py` |
| 1d | CHECKPOINT_PATH 硬编码改用 L1 | `L4_1_models/base/model_interface.py` 的 `CHECKPOINT_PATH` 改用 `CHECKPOINTS_DIR` |

### P2：中等优先级统一

| # | 任务 | 操作 |
|---|------|------|
| 2a | SEP 分隔符统一 | 在 L2 提炼 `DEFAULT_SEP`，10 处改为导入 |
| 2b | CURRICULUM_* L5 改从 L2 导入 | `L5_2_services/training/optimization/curriculum.py` 改为 re-export |
| 2c | DEFAULT_CONFIG_FILES 三处统一 | 保留 L2 定义，L4/L5 改为导入 |

---

## 三、变更历史

| 日期 | 步骤 | 状态 |
|------|------|:---:|
| 2026-07-10 | 文档创建 | ✅ |
| 2026-07-10 | P0: MEMORY_DIR 统一 + L5 path_constants 改桥接 + 4处引用改 L1 | ✅ |
| 2026-07-10 | P1: OLLAMA_URL 4→1 + 重复枚举 2组改 re-export + CHECKPOINT_PATH 改 L1 | ✅ |
| 2026-07-10 | P2: SEP 10→1 + CURRICULUM_* L5→L2 + DEFAULT_CONFIG_FILES 3→1 | ✅ |
| 2026-07-10 | 验证：健康率 99.7%(3643/3672) + verify_integration ALL PASSED | ✅ |
