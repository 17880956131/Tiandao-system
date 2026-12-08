# P42: 全脑模型数据加载缺口分析与优化方案

## 1. 问题定位

### 1.1 数据总览

| 维度 | 数值 |
|------|------|
| data/ 总文件数 | 47,794 |
| data/ 总大小 | 34.24 GB |
| 当前实际加载 | 411 MB (1.2%) |
| 未利用数据 | ~33.8 GB (98.8%) |

### 1.2 目录分布

| 目录 | 文件数 | 大小 | 占比 | 加载状态 |
|------|--------|------|------|----------|
| `checkpoints/` | 13 | 14.9 GB | 43% | 仅加载 step_00000030.pt |
| `datasets/` | 221 | 12.4 GB | 36% | 未加载（训练数据） |
| `weights/` | 46,547 | 6.3 GB | 18% | 未加载（分离权重） |
| `self_evolving/` | 3 | 651 MB | 2% | 未加载 |
| `seeds/` | 3 | 689.5 MB | 2% | 未加载（Qwen GGUF） |

### 1.3 检查点文件详情

| 文件 | 大小 | 含义 |
|------|------|------|
| `step_00000001.pt` | 6.4 GB | 初始训练检查点（含完整 optimizer state） |
| `latest.pt` | 6.4 GB | 最新 = step_00000001（同文件） |
| `trunk_brain.pt` | 1.3 GB | 主脑干检查点 |
| `step_00000030.pt` | 411 MB | 第30步精简检查点（仅 model_state_dict） |
| `self_evolving/tiandao_main.pt` | 651 MB | 自进化产出 |
| `seeds/Qwen3.5-0.8B.gguf` | 494 MB | 种子语言模型 |
| `seeds/mmproj-Qwen3.5-0.8B-f16.gguf` | 195 MB | 多模态投影器 |

## 2. 根因分析

### 2.1 `_load_checkpoint()` 三处结构性缺陷

**缺陷1：找到第一个成功即 break**

```python
# dynamic.py L453-458 (修复前)
if total_loaded > 0:
    ...
    break  # 成功加载即停止 ← 违反"迭代叠加加载"设计意图
```

导致：`step_00000030.pt`（411 MB）加载成功后，`latest.pt`（6.4 GB）和 `trunk_brain.pt`（1.3 GB）被跳过。

**缺陷2：仅硬编码 3 个路径**

```python
checkpoint_paths = [
    "data/checkpoints/self.assembling.model/step_00000030.pt",
    "data/checkpoints/self.assembling.model/latest.pt",
    "data/checkpoints/trunk_brain.pt",
]
```

未包含 `self_evolving/tiandao_main.pt`（651 MB）、`step_00000001.pt`（6.4 GB）。

**缺陷3：未集成 FourSeparationManager**

`weights/separated/` 目录下的组件级权重（按四分离架构存储）完全未被加载。

### 2.2 权重匹配率分析

| 检查点 | 参数总数 | 匹配数 | 匹配率 | 未匹配原因 |
|--------|----------|--------|--------|------------|
| step_00000030.pt | 121 | 111 | 91.7% | intent_bias_mlp 维度变更 [16]→[128] |
| trunk_brain.pt | ? | ? | ? | 未加载 |
| tiandao_main.pt | ? | ? | ? | 未加载 |

## 3. 优化方案

### 3.1 `_load_checkpoint()` 改为迭代叠加加载

```
优先级顺序（轻→重）:
  1. step_00000030.pt (411 MB) — 最精简，基础权重
  2. trunk_brain.pt (1.3 GB)  — 主脑干权重覆盖
  3. self_evolving/tiandao_main.pt (651 MB) — 自进化叠加
  4. step_00000001.pt (6.4 GB) — 可选完整检查点（大文件，默认跳过）
  5. latest.pt (6.4 GB)        — 同 step_00000001，跳过
```

叠加规则：
- 每个检查点独立加载到匹配的组件
- 后加载的覆盖先加载的同名参数（优先级高的覆盖优先级低的）
- 累计统计总加载参数数

### 3.2 集成 FourSeparationManager

加载 `weights/separated/<component_name>/weights.pt` 下每个组件的分离权重。

### 3.3 大文件智能跳过

大于 2 GB 的检查点默认跳过（通常是含 optimizer state 的完整快照），可通过配置启用。

### 3.4 预期效果

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| 加载文件数 | 1 个 | 3-5 个 |
| 加载数据量 | 411 MB | ~2.4 GB（含 trunk + self_evolving） |
| 参数覆盖率 | 基于单一检查点 | 多检查点叠加，覆盖率显著提升 |
| 组件覆盖 | 仅 SelfAssemblingModel | SelfAssemblingModel + trunk 脑区组件 |

---

## 4. 执行核实（2026-08-06，TASK_P42 代码已实现）

方案三处缺陷的代码修复**均已落地**（dynamic.py）：

| 缺陷 | 实现位置 | 状态 |
|------|---------|------|
| 缺陷1 成功即 break → 迭代叠加加载 | [`_load_checkpoint()` L1410-1546](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L1410-L1546) | ✅ 已实现（遍历 4 检查点，后者覆盖前者同名参数） |
| 缺陷2 硬编码 3 路径 → 扩展路径 | 同上 checkpoint_specs（step_00000030/trunk_brain/self_evolving tiandao_main/latest） | ✅ 已实现 |
| 缺陷3 未集成分离权重 | [`_load_separated_weights()` L1548](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L1548) | ✅ 已实现（separated/ + migrated/ 扫描加载） |
| 大文件智能跳过 | _load_checkpoint heavy_mb_threshold=2048 配置化 | ✅ 已实现 |

装配接线（dynamic.py L710-718）：`_load_refined_weights()` 优先 → 空则 `_load_checkpoint()` + `_load_separated_weights()` 回退，全链路在岗。

**结论**：TASK_P42 代码实现完成，文档状态滞后（原标"设计中"）。后续若需实证加载效果，可在系统启动装配日志观察 Phase2.5 实际加载文件/参数数。
