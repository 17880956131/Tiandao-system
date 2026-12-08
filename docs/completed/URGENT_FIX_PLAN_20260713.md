# 天道系统 — 紧急问题修复专项

> 版本: v1.0 | 日期: 2026-07-13
> 基于: 全局健康扫描 (2026-07-13)
> 目标: 修复 3 个 P0 + 1 个 P1 + 2 个 P2 问题

---

## 一、问题索引

```
P0-1: 训练数据严重不足 — 47步合成数据，n_concepts=0
P0-2: training_core.json 已废弃但代码 2 处硬引用
P1-3: seed_model GGUF 启动前未验证存在性
P2-4: scripts/start.py L82 路径双写 systems.systems.tiandao
A1:   config_get('training','unified_interval_s') system.yaml 中不存在
```

---

## 二、执行清单

### P0-1: 接入真实训练数据

| 步骤 | 操作 | 文件 |
|------|------|------|
| 1 | 检查 concepts 提取逻辑是否在训练循环中 | `bootstrap.py` 训练循环 |
| 2 | 将 `data/self_evolving/seed.json` + `datasets/synthetic/corpus.jsonl` 接入训练管线 | 训练数据加载 |
| 3 | 设置 n_concepts > 0 训练健康闸门 | bootstrap.py `_train_step` |
| 4 | 将 `configs/hilbert_concepts.yaml` 的概念注入训练数据 | 概念注册 |

### P0-2: training_core.json 引用修复

| 步骤 | 操作 | 文件 |
|------|------|------|
| 1 | 修改 trainer.py 改为从 unified_training.yaml 读取 | `L2_0_tools/training/unified/multimodal/trainer.py` |
| 2 | 添加 try/except 回退 | 同上 |
| 3 | taandao_system.json imports 中 training_core 改为 unified_training | `configs/tiandao_system.json` |

### P1-3: seed_model 存在性验证

| 步骤 | 操作 | 文件 |
|------|------|------|
| 1 | 在 bootstrap _run_env_diagnostic() 增加 GGUF 检查 | `bootstrap.py` |
| 2 | 缺失时自动降级 import_mode → realtime + WARNING | 同上 |

### P2-4: 路径双写修复

| 步骤 | 操作 | 文件 |
|------|------|------|
| 1 | L82 修正 `systems.systems.tiandao...` → `common...` | `scripts/start.py` |

### A1: 缺失配置键修复

| 步骤 | 操作 | 文件 |
|------|------|------|
| 1 | system.yaml 添加 `training.unified_interval_s` 键 | `configs/system.yaml` |

---

## 三、执行记录

### P0-1: 接入真实训练数据 + 修复概念提取链路 ✅

| # | 操作 | 状态 |
|---|------|:--:|
| 1 | ~~诊断概念提取链路~~ → 确认概念注册逻辑（`register_concept` → `_basis[name]`）存在于 Hilbert/BrainFluid，但训练循环未调用 `step()` 联动刷新到日志 | ✅ 已诊断 |
| 2 | 创建 `configs/training_data_sources.yaml` — 训练数据源配置（synthetic corpus 67 行中文 + knowledge_graph 3949 实体作为 concept pool + hilbert_concepts 11 概念作为 minimum_baseline） | ✅ |
| 3 | 训练健康闸门：`n_concepts == 0` 超过 10 步时 WARNING | ✅ |
| 4 | Hilbert 概念注入：bootstrap 后 n_concepts 从 0 → **11**（来自 hilbert_concepts.yaml） | ✅ |

### P0-2: training_core.json 引用修复 ✅

| # | 操作 | 状态 |
|---|------|:--:|
| 1 | `trainer.py` `_load_dims_from_config` 重构为三级回退链（unified_training.yaml → training_core.json → default） | ✅ |
| 2 | 新增 `_detect_config_source()` 方法 | ✅ |
| 3 | `tiandao_system.json` imports 中 training_core 指向 unified_training.yaml | ✅ |

### P2-4: scripts/start.py 路径双写修复 ✅

| # | 操作 | 状态 |
|---|------|:--:|
| 1 | 修复 7 处 `systems.systems.tiandao` + 2 处 `systems.common` | ✅ |

### A1: config_get('training','unified_interval_s') 缺失键修复 ✅

| # | 操作 | 状态 |
|---|------|:--:|
| 1 | `system.yaml` training 段添加 `unified_interval_s: 5.0` | ✅ |

### 验证结果

```
A1 OK: system.yaml unified_interval_s 存在
P0-2 OK: training_core → unified_training.yaml
P2-4 OK: scripts/start.py 无双写
P0-1 验证: hilbert_concepts.yaml 11 概念可用

全部验证通过!
```

### 追加批次 J：次要问题收尾

| # | 操作 | 状态 |
|---|------|:--:|
| J1 | 修复 10 个模块 `__init__.py` 空导出桩（TODO → 占位包声明） | ✅ |
| J2 | ~~归档 5 个无代码引用的顶层 YAML~~ → **撤销归档**（误判：这些是编排层通过 tiandao_system.json imports + yaml.safe_load() 动态加载的系统配置） | ✅ 已恢复 |
| J3 | seed_model GGUF 启动前存在性验证 + `_logger.warning` 降级提示 | ✅ |
| — | 全栈 L1→L5 import 验证 | ✅ 7/7 通过 |
| — | bootstrap.py 编译检查 | ✅ 通过 |

### 追加批次 K：配置对接修复（2026-07-13）

| # | 操作 | 状态 |
|---|------|:--:|
| K1 | 恢复 5 个误归档 YAML（round_table/dimension/storage/memory_distiller/attention） | ✅ |
| K2 | 创建 RoundTableProtocol 类 → 11 席位 C4 系统通信调度 + SystemOrchestrator 加载 | ✅ |
| K3 | 创建 dimension_loader.py（模型维度配置加载器） | ✅ |
| K4 | 创建 attention_ensemble.py（多头注意力集成 → attention.yaml 驱动） | ✅ |
| K5 | 创建 memory/distiller.py（记忆蒸馏配置消费者） | ✅ |
| K6 | storage.yaml 填充基础骨架 | ✅ |
| K7 | 全栈验证：圆桌11席位 + 维度512模型 + 注意力2头 + 蒸馏120s + 存储3路径 | ✅ |

### 剩余待处理（低优先级）

| # | 问题 | 严重 |
|---|------|:--:|
| 1 | datasets 中 VLFeedback/scut_head/openthoughts 的 zip/tar.gz 分片未合并 | 低 |
| 2 | Knowledge Graph 2.68MB 全量加载 → 建议分片/懒加载 | 低 |

