# P43: 权重管理混乱治理 — 统一提炼与注册方案

## 1. 现状：权重碎片化失控

### 1.1 量化数据

| 维度 | 数值 |
|------|------|
| 权重相关文件总数 | **46,542** |
| 权重总大小 | **21.95 GB** |
| 不同存储目录 | **23 个** |
| 不同文件格式 | 6 种 (.pt .safetensors .npz .npy .nshard .gguf) |
| 可实际加载的 | **< 2%** |

### 1.2 五类问题权重

| 类别 | 目录 | 文件数 | 大小 | 问题 |
|------|------|--------|------|------|
| **碎片坟场** | `weights/refined/library/unknown_npz/` | 46,448 | 474 MB | 来源不明，无组件归属，无法使用 |
| **归档死权重** | `weights/archive/` | 22 | 1.3 GB | 永不被加载，纯占空间 |
| **迁移未集成** | `weights/migrated/` | 22 | 1.0 GB | safetensors 已迁移但从未接入加载流程 |
| **大文件重复** | `checkpoints/` | 2×6.5 GB | 13 GB | `step_00000001.pt` = `latest.pt`，两份完全相同的 6.5 GB |
| **散落孤立** | `weights/modal_*`, `weights/trunk`, `weights/fusion` 等 | 22 | 1.5 GB | 各管各的命名空间，互不对应 |

### 1.3 根因链

```
训练产出 ─→ 保存到 checkpoints/   (step_00000001.pt, step_00000030.pt)
                  │
                  ├─→ 复制到 weights/core/   (tiandao_main.pt)      ← 不同格式
                  ├─→ 分离到 weights/separated/  (四分离)            ← 不同命名
                  ├─→ 归档到 weights/archive/  (旧版本)             ← 死数据
                  ├─→ 迁移到 weights/migrated/  (safetensors)       ← 未接入
                  ├─→ 碎片到 weights/refined/  (npz)               ← 不可用
                  └─→ 自进化到 self_evolving/  (tiandao_main.pt)    ← 损坏
                                                      
加载入口: _load_checkpoint() 只知道 3 个硬编码路径 ← 只够覆盖 1%
```

核心矛盾：**产出端（训练/保存）和消费端（加载/推理）之间没有统一的权重注册和提炼机制**。

## 2. 解决方案：WeightRefinery（权重提炼器）

### 2.1 架构

```
                     ┌─────────────────────────────┐
                     │     WeightRegistry           │
                     │  configs/weight_registry.yaml │
                     │  (所有权重文件的统一注册表)      │
                     └──────────┬──────────────────┘
                                │
  ┌─────────────────┐  ┌───────▼──────────┐  ┌──────────────────┐
  │ Scanner          │  │  WeightRefinery  │  │  UnifiedLoader   │
  │ 扫描所有权重目录   │─→│  提炼+去重+合并   │─→│  统一加载入口      │
  │ 提取state_dict   │  │  输出到refined/  │  │  DynamicBrain     │
  └─────────────────┘  └───────┬──────────┘  │  Assembler调用    │
                               │              └──────────────────┘
                    ┌──────────▼──────────┐
                    │  weights/refined/    │
                    │  ├── self_assembling_model/
                    │  │   └── weights.pt  (合并后的权威权重)
                    │  ├── trunk_brain/
                    │  │   └── weights.pt
                    │  ├── manifest.json   (提炼报告)
                    │  └── ...
                    └─────────────────────┘
```

### 2.2 三步流程

#### Step 1: 扫描 (Scanner)
- 遍历 23 个权重目录
- 对每个文件：提取 state_dict，记录 key 命名空间前缀
- 输出扫描报告 → 写入 registry

#### Step 2: 提炼 (Refinery)
- 按组件名归并所有权重来源
- 去重：同一文件的多份副本 → 保留最新的
- 合并：同一组件的多个检查点 → 按优先级叠加
- key 重映射：旧命名 → 当前命名（如 `encoder_vision_encoder.*` → `layers.vision_encoder.*`）
- 输出到 `weights/refined/<component>/weights.pt`

#### Step 3: 统一加载 (UnifiedLoader)
- `DynamicBrainAssembler` 初始化时调用 `_load_refined_weights()`
- 单一入口，遍历 `weights/refined/` 下所有组件
- 替代分散的 `_load_checkpoint()` + `_load_separated_weights()`

### 2.3 优先级规则

同一组件多个来源时：

| 优先级 | 来源 | 原因 |
|--------|------|------|
| 1 (最高) | `weights/separated/` | 四分离规范存储，最新 |
| 2 | `checkpoints/self.assembling.model/` | 训练检查点 |
| 3 | `weights/migrated/` | 旧格式迁移 |
| 4 (最低) | `weights/archive/` | 历史版本，仅参考 |

### 2.4 清理清单

| 操作 | 目标 | 释放空间 |
|------|------|----------|
| 删除 `latest.pt`（与 step_00000001 重复） | `checkpoints/self.assembling.model/latest.pt` | **6.5 GB** |
| 归档 `step_00000001.pt`（含 optimizer，推理不需要） | 移到 `archive/training_snapshots/` | 6.5 GB → 不占加载路径 |
| 清理 `refined/library/unknown_npz/` | 46,448 个碎片 | 474 MB |
| 标记 `archive/` 为可删除 | 22 个归档文件 | 1.3 GB |
| `migrated/` 提炼后移除原始文件 | 22 safetensors | 1.0 GB |
| **预估释放** | | **约 16 GB** |

## 3. 实现计划

### Phase 1: 注册表
- 创建 `configs/common/weights/weight_registry.yaml`
- 记录每个权重文件的组件归属、格式、状态

### Phase 2: 提炼器
- 实现 `src/common/L4_1_models/matrix/weight_refinery.py`
- `WeightRefinery.scan()` — 扫描所有权重
- `WeightRefinery.refine()` — 提炼+去重+合并
- 命令行入口: `python -m common.L4_1_models.matrix.weight_refinery`

### Phase 3: 统一加载
- 替换 `dynamic.py` 中的 `_load_checkpoint()` + `_load_separated_weights()`
- 为 `_load_refined_weights()` — 从 `weights/refined/` 加载

---

## 4. 执行记录（2026-08-06，P43 任务推进）

### 4.1 三步实现均已落地（代码核实）

| 阶段 | 实现 | 状态 |
|------|------|------|
| Phase 1 注册表 | `configs/common/weights/weight_registry.yaml`（补丁19 已建，种子/权重登记） | ✅ |
| Phase 2 提炼器 | `common/L4_1_models/matrix/weight_refinery.py`（WeightRefinery：scan/refine/report + CLI） | ✅（含本次修复） |
| Phase 3 统一加载 | `dynamic.py _load_refined_weights()` L1656，装配 L710 优先加载，空回退检查点+分离 | ✅ |

### 4.2 本次修复 3 个运行时 bug（WeightRefinery 原不可用）

| Bug | 位置 | 修复 |
|-----|------|------|
| `duplicates_found += 1` 遇 None 报 TypeError | _detect_duplicates L316 | 安全累加 `(or 0) + 1` |
| `reclaimable_mb:.1f` 遇 None 格式化崩溃 | report L540 | `(or 0.0)` |
| `refined_components.append` 遇 None 报 AttributeError | refine L386/410 | `__init__` 统一初始化集合字段为空列表 |

### 4.3 修复后实证

```
scan:   149 文件 / 3381.1 MB / 2.0s（active 55 / duplicate 79 / heavy 1 / corrupted 0）
refine --dry: 30 组件提炼方案生成 / 2.7s（dry-run 仅分析未写入）
```

### 4.4 真实 refine + 清理（2026-08-06 用户确认执行）

| 步骤 | 结果 |
|------|------|
| 真实 refine | ✅ 30 组件提炼写入 `weights/refined/`（+manifest），产物验证 **31/34 组件可加载 0 错误** |
| 清理碎片 | ✅ 删除 `refined/library/unknown_npz/` **46,448 文件 / 488.3 MB**（零代码引用，WeightRefinery SKIP_DIRS 本就不扫描它） |
| 清理核实 | ⚠️ 文档清理表中 6.5GB latest.pt 重复 / archive 1.3GB / separated 等**均已不存在**（7/26 后先前治理已清，如实：latest.pt 现仅 2.4KB、archive/separated 空、migrated 18 文件 4.5MB） |

**P43 收尾状态**：三步实现 + bug 修复 + 真实 refine + 碎片清理全部完成。`_load_refined_weights()` 装配优先加载（dynamic.py L710-714），refined/ 有 34 组件权威权重。清理释放约 488MB（真实现状下主要回收目标即碎片坟场；文档预估 16GB 基于 7/26 旧数据，实际大文件先前已清）。
