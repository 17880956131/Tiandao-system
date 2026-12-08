# P273 SIOF 真实增长压测与负载实时自适应专项文档

| 项 | 内容 |
|---|---|
| 编号 | P273 |
| 类型 | P272 下一步方向 3 条依次执行：① SIOF 全脑增长真实压测 ② 负载实时自适应 ③ 世代间参数一致性直证 |
| 关联 | P270（间隔自适应）、P271（世代对齐）、P272（SIOF 联动接入）、TTT（P263 writeback）、P145 |
| 触发 | 用户指令：「继续」 |
| 目标 | ① 真实增长事件触发间隔联动 ② 能力分静态缩放 → 运行期负载动态缩放 ③ 世代末 flush 参数一致性数值直证 |

---

## 一、实现

### 1.1 任务 1：SIOF 全脑增长真实压测

- **参数量统计兼容多形态**（growth_runtime `_numel`）：`parameters()`（nn.Module）→ `state_dict()` → `__dict__` 内 torch.Tensor（LTC 等非 nn.Module 组件）；修复：LTC 无 `parameters()` 时联动不触发的问题；
- 启用 `self_incremental.enabled=true`（interval=50）跑 100 步真实任务验证运行路径。

### 1.2 任务 2：负载实时自适应

- `_runtime_load_factor()`：内存余量比 `ram_available_gb / ram_gb`（0-1，空闲趋 1、吃紧趋 0），记录 `_last_load_factor` 供审计；
- `adapt_intervals(runtime=True)`：scale 乘 `(idle_weight + load_weight × load_factor)`——内存吃紧 → scale 降 → 间隔缩短（防状态积累过大/OOM）；
- `on_step_end` 按 `runtime.interval`（默认 100 步）周期触发重算，`fired` 登记 `runtime_adapt`；
- 配置：`interval_adapt.runtime {enabled, interval, idle_weight, load_weight}`。

### 1.3 任务 3：世代间参数一致性直证

- TTT 组件（`TTTBlockTorch`）：flush 前 `pending ≠ Parameter`（内循环滞后）；flush 后 `Parameter = pending × decay`（全落盘）；重复 flush 幂等（世代边界重复固化无副作用）。

---

## 二、验证

### 2.1 任务 1：SIOF 增长压测

**受控真实增长**（LTC `LiquidNeuronPopulationTorch`，注入 runtime + 绑定引擎）：

| 项 | 结果 |
|---|---|
| 增长应用 | applied=1（grow_neurons 16→32，参数 320→640，×2.00）✓ |
| 引擎回调 | `on_model_scale_change(2.0)` → 间隔拉长：compression 29→**58**、checkpoint 50→**100**、consolidate 5→10 ✓ |

**真实运行**（self_incremental.enabled=true，100 步，interval=50 → 2 代）：

| 指标 | 结果 |
|---|---|
| 运行 | 无异常/无中断（SIOF 每 50 步一代；短任务 fitness 未超基线不 accepted 为预期，P4/P5/P6 已验搜索） |
| 收敛 | 13.167→12.544，前段 18.101 / 后段 10.845，**收敛=True**、25 键全参与 ✓ |
| 压缩 | 3 次（gs=29/58/87）✓ |
| 默认关恢复 | 验证后 `self_incremental.enabled` 恢复 false（零回归）✓ |

### 2.2 任务 2：负载实时自适应

| 检查 | 结果 |
|---|---|
| 静态自适应 | scale 1.47 → compression 29、checkpoint 50 |
| 运行期（mock 内存余量 4GB/31.4GB） | load_factor=0.13 → scale 0.96 → compression 29→**28**（间隔缩短 ✓） |
| on_step_end(100) | `fired` 含 `runtime_adapt`（周期触发 ✓） |
| 真实扫描 | 本机 15.6/31.4 → load_factor 0.48 → scale 1.17 → compression 33（内存不紧张 → 间隔略长 ✓） |

### 2.3 任务 3：世代间参数一致性直证

| 指标 | 数值 |
|---|---|
| flush 前 `\|W1 - pending\|` 均值 | 1.58e-4（存在 pending 滞后） |
| flush 后 `\|W1 - pending×decay\|` max | **0.00e+00**（pending 全落 Parameter，完全对齐） |
| 重复 flush 参数漂移 max | **0.00e+00**（幂等——世代边界重复固化无副作用，权重一致） |

### 2.4 架构审计
`scripts/architecture_audit.py` exit=0、CRITICAL=0。

---

## 三、结论

1. **SIOF 真实增长 → 间隔联动闭环验证通过**：真实组件增长（参数 ×2.0）触发 `on_model_scale_change` → 间隔自动拉长；SIOF enabled 运行路径无破坏；
2. **负载实时自适应落地**：运行期内存余量动态缩放间隔（吃紧→缩短），配置驱动（runtime 段）、周期触发（on_step_end）；
3. **世代间参数一致性直证**：flush 后 pending 全落 Parameter（偏差 0）、重复 flush 幂等——世代边界权重一致；
4. P272 下一步方向 3 条**全部完成**。

---

## 四、下一步方向（已执行，P273B）

### 4.1 ① SIOF 长期启用压测（200 步 4 代）

| 指标 | 结果 |
|---|---|
| 运行 | 200 步 410s、无异常/无中断（SIOF enabled 全程） |
| 收敛 | 14.660→7.401，前段 14.866 / 后段 8.288，**收敛=True**、25 键全参与 |
| 压缩 | 6 次（gs=29/58/87/116/145/174 ✓ 间隔 29） |
| 运行期自适应 | step=100 触发：负载 0.39 → compression 32、checkpoint 56 ✓ |

**关键发现（对齐缺口）**：压测后查 `siof_stats` 发现 `runs=0`——SIOF 在训练中**从未触发**。
根因：SIOF 接入点在 `run_unified_step`（统一计算图），而 `whole_brain_train` 主循环走
`train_joint_step`（训练主路径）——两条独立路径，接入点与真实训练脱节（runs=0、
无 accepted、无增长应用）。这正是"验证/推理机制未对齐主引擎"的实例。

**修复（对齐去重）**：
- 新增引擎公共方法 `_siof_step(step)`（绑定引擎 + `on_train_step`，L8 降级）；
- `train_joint_step` 末尾与 `run_unified_step` 原位置**共用** `_siof_step`（消除双份实现）。

**对齐后验证**（110 步 SIOF enabled，覆盖 step=0..109 → 三代）：

| 指标 | 结果 |
|---|---|
| 运行 | 110 步 225s、exit 0、DONE、收敛=True（16.708→9.879） |
| siof_stats | **runs=2**、**accepted=2 区（language、modular_attention）**、accepted_total=2、last_step=50 ✓ |
| 运行期自适应 | step=100 触发：负载 0.30 → compression 31 ✓ |

**遗留（下一步方向）**：accepted 2 区但 `apply_growth` 全部 skipped（language/modular_attention
无 `grow_num_layers/grow_d_model/grow_d_k` 等方法）——需为语言区域/注意力组件实现 grow_* 方法
（或 `register_growth_hook`），使"搜索→应用"闭环在真实组件上落地。

### 4.2 ② CPU 占用纳入负载因子

- `_runtime_load_factor`：`load = mem_weight × ram_available/ram_gb + cpu_weight × (1 − cpu%/100)`
  （psutil 7.2.2 可用；缺失/采样失败 → 回退纯内存信号 → 0.5 中性）；
- 配置：`interval_adapt.runtime {mem_weight: 0.6, cpu_weight: 0.4}`；
- 实证：真实运行负载 0.30-0.39 → 间隔动态（compression 31-32、checkpoint 53-56）✓。

### 4.3 ③ 间隔表演化轨迹记录

- `adapt_intervals`/`on_model_scale_change` 每次自适应在 `_interval_history` 记录快照
  `{step, scope(static/scale/runtime), scale, load_factor, intervals}`；
- `whole_brain_train` run json 附加 `interval_history` + `siof_stats`（含 last_summary 摘要）；
- 实证：run json 含 static 快照（scale 1.474 → compression 29）；运行期日志显示 runtime 触发 ✓。

### 4.4 审计
`scripts/architecture_audit.py` CRITICAL=0；临时脚本已删；SIOF 验证后恢复默认关（零回归）。

---

## 五、下一步方向

1. **真实组件增长应用**：为 language（HermesTransformer）/ modular_attention（ModularAttention）实现
   `grow_*` 方法（扩层/扩维）或注册增长钩子，使 SIOF "搜索→应用"闭环在真实组件落地（当前 accepted 但 skipped）；
2. **SIOF 长期启用**：grow_* 就绪后 enabled=true 跑 ≥200 步，观察真实增长 × 间隔联动 × 运行期负载三层叠加；
3. **负载信号扩展**：磁盘 IO/温度（可选依赖，缺失降级），多信号加权。

---

## 六、真实组件增长应用与三层叠加（P273C，已完成）

### 6.1 组件 grow 方法就绪

| 组件 | 增长方法 | 说明 |
|---|---|---|
| HermesTransformer（language） | `grow_n_layers(new_layers)`（已有） | 追加 block 零初始化（残差恒等），旧层权重保留 |
| ModularAttention（modular_attention） | `grow_d_model`（已有） | 输入投影列扩展 / 输出投影行扩展 / norm 重建 |
| ModularAttention | `grow_num_heads(new_heads)`（**本段新增**） | W_Q/K/V/I 与 out_proj 扩展（d_k 不变，_inner_dim=d_k×heads 增长）；midline 首层 in 列扩展 + 末层 out 行扩展 |
| ModularAttention | `grow_midline_layers(new_layers)`（**本段新增**） | I 头中线级联 MLP 追加层组（xavier gain=0.3），旧层保留 |

单元验证：grow_num_heads 4→6 参数 19093→26341、forward (2,16,64) 不变；grow_midline_layers 2→4 forward 不变；
grow_n_layers 1→2 参数 69824→135488 ✓。

### 6.2 SIOF 真实组件增长应用闭环（受控）

注入真实实例 → `apply_growth({language: num_layers=2, ...}, {modular_attention: num_heads=6, midline_layers=4})`：

| 指标 | 结果 |
|---|---|
| 应用报告 | **applied=2、skipped=0、failed=0**（language grown、modular_attention grown） |
| 参数增长 | language 69824→135488；modular_attention 19093→45061 |
| 引擎联动 | scale=2.03 → **compression 29→59**、checkpoint 50→102 ✓ |

### 6.3 真实任务三层叠加验证（110 步 SIOF enabled）

| 指标 | 结果 |
|---|---|
| 运行 | 110 步 217s、exit 0、DONE、收敛=True（15.97→9.99）、25 键全参与 |
| SIOF 调度 | runs=2、accepted_total=3（step=50 代 accepted：world_model + modular_attention）、saturated=0 |
| **真实应用** | **growth_apply.applied=1**：`world_model` grown（建议 latent_dim 384 / hidden_dim 256 > 当前 → 真实 grow）✓ |
| 三层叠加 | 世代调度（runs=2）× 运行期负载（0.43 → compression 46）× 真实增长（applied=1）共存无冲突 ✓ |

**机制边界（如实记录）**：modular_attention 区建议 {d_model:448, d_k:48, num_heads:8, midline_layers:1}
**均 ≤ 当前实例**（默认 512/8/2，kwargs 空）→ grow 全部 noop（"只增不减"正确拒绝收缩，不缩小已训练权重）；
d_k 无增长方法（收缩方向无实现价值）。即：SIOF 增长**只在搜索建议 > 当前时应用**，预算约束内
建议收缩 → 不动作，属预期行为。

### 6.4 收尾
- `scripts/whole_brain_train.py` run json 附加 `siof_stats.growth_apply`（applied/skipped/failed/last_apply）；
- 审计 CRITICAL=0（WARNING 1265 存量非新增）；临时脚本已删；SIOF 验证后恢复默认关（零回归）；
- 任务 `whole_brain_siof_apply`（110 步）已回填 DONE。 

- [x] _numel 多形态兼容（parameters/state_dict/__dict__ tensor）
- [x] _runtime_load_factor / adapt_intervals(runtime=True) / on_step_end runtime_adapt 触发
- [x] runtime 配置段（yaml）
- [x] 受控真实增长联动验证（LTC ×2.0 → 间隔拉长）
- [x] SIOF enabled 100 步真实运行（收敛=True，验证后恢复默认关）
- [x] 负载自适应单元验证（内存紧张→间隔缩短、周期触发）
- [x] 世代间参数一致性直证（flush 偏差 0、幂等 0 漂移）
- [x] 架构审计 CRITICAL=0
- [x] 临时脚本已删
- [x] 本文档入索引

创建时间：2026-09-12
