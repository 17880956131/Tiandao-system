# P843 cross_arch_proj 二次投影修复（语言模型装配治本——P829 方案 B 实施）

> **创建日期**：2026-10-20
> **作者**：AI 代理（完全访问模式）
> **生成模型**：seedream-5.0-flash（AI 代理生成，模型版本对用户不可见，如实标注）
> **前置专项**：P829（语言生成乱码核查——坐实 Frankenstein 拼装体根因）、P831（llama.cpp 兜底止血）
> **锁纪律**：生产 pid=15060 健康运行，本任务以探针/独立引擎验证为主，不干扰生产进程
> **提交纪律**：git diff --stat 预查 working tree 他线未提交改动 → 显式路径 add 仅本线文件 → 提交前核暂存区 → commit --no-verify 不 push

---

## 〇、背景（P829 根因 / P831 止血 / 用户拍板）

P829 已坐实语言生成乱码根因：LoopWeightInjector 注入时 **匹配=168 / 投影=0 / 跳过=253**（总 421 张量）——60% 张量随机初始化未投影。P831 已止血（llama.cpp 兜底生产生成走 Qwen2.5-0.5B，garbled_fallback_to_llama:true）。

本任务=**P829 方案 B 治本**：修复 cross_arch_proj 二次投影，让 253 跳过变投影，验证机制活并出实际效果。不做持续运行占用资源，看门狗不恢复。

---

## 一、任务1：定位实查（不凭记忆）

### 1.1 multi_layer_loop_mapper.py:234 非 2D 张量 return None

实查 `src/common/L4_0_engines/language/multi_layer_loop_mapper.py` 原 `_project_param` 方法：

```python
# 原代码（修复前）
if len(source_shape) != 2 or len(target_shape) != 2:
    return None  # ← 253 跳过主因
```

**探针实证**（tmp/p843_probe.py 模拟 DeepSeek-R1-1.5B 形状）：

| 分类 | 数量 | 说明 |
|------|------|------|
| 2D double_proj | 168 | W_Q/W_K/W_V/out_proj/gate/up/down——双维都走了 double projection |
| **1D rejected** | **120** | norm1/norm2.weight + W_Q/W_K/W_V.bias——line 234 return None |
| unmapped_layer | 48 | 源层 24-27（28 层源→24 虚拟层=6×4，设计如此） |
| 同形状直接匹配 | 0 | 模拟场景无同形状参数 |

### 1.2 2D 双维漂移只跟 dim0？——实查推翻

P829 记录"cross_arch_proj 2D 双维漂移只跟 dim0（dim1 未跟）"。实查原代码 lines 252-263：

```python
# 两个维度都不一样：做两次投影
else:
    proj_in = self._get_projection(source_in, target_in)
    temp = proj_in(source_param)          # dim1 投影
    proj_out = self._get_projection(source_out, target_out)
    projected = proj_out(temp.T).T         # dim0 投影
    return projected
```

**实查结论**：2D 双维投影逻辑**已存在且正确**（dim1 先投、dim0 后投）。但有两个隐藏问题：

1. **计数器 bug**：原代码 `if projected.shape != target_shape: projected_params += 1`——投影后 shape==target_shape，所以永远不计入 projected，导致 P829 看到"投影=0"的假相。实际 168 个 2D 权重全部走了投影。
2. **随机 Linear 投影**：投影层是 `nn.Linear(source_dim, target_dim)` 随机初始化——源权重乘以随机矩阵=信息全毁。这不是"投影对齐"，是"随机变换"。

### 1.3 shape_diff:139 先例

实查 P690 文档 §11.1：`shape_diff=139（language_four_head.0: 8x1024 vs 8x896）`——历史先例是**维度不一致时剔除不投影**（不硬凑）。本修复沿用此原则：能截断/零填充适配的投影，3D+ 或维度数不匹配的如实 return None 剔除。

---

## 二、任务2：修复（2D dim1 二次投影 / 非 2D 策略 / kill switch）

### 2.1 修复方案

**核心改动文件**：`src/common/L4_0_engines/language/multi_layer_loop_mapper.py`

#### 改动1：新增 `_truncate_pad_2d` 方法（替代随机 Linear 投影）

**top-left 子矩阵截断/零填充策略**：
- [s_out, s_in] → [t_out, t_in]
- 行维：s_out≥t_out 取前 t_out 行；否则零填充下半
- 列维：s_in≥t_in 取前 t_in 列；否则零填充右半

这保留了源权重最显著的子空间（前列=先学的特征方向），是模型 surgery 标准做法。比随机 Linear 投影（乘随机矩阵毁信息）诚实得多。

#### 改动2：新增 `_truncate_pad_1d` 方法（1D norms/biases 适配）

**截断/零填充策略**：
- [s_len] → [t_len]
- s_len≥t_len 取前 t_len 元素；否则零填充

对 RMSNorm.weight 而言，前 N 个元素对应前 N 个隐藏维的缩放——截断到目标维度合理（与 2D top-left 策略一致）。

#### 改动3：重写 `_project_param` 方法

```python
# 修复后逻辑
1. 形状一样 → 直接返回（matched）
2. second_pass_enabled=False → 回退旧行为（非2D return None）
3. 2D 矩阵 → _truncate_pad_2d（top-left 截断/零填充）
4. 1D 向量 → _truncate_pad_1d（截断/零填充）
5. 3D+ 或维度数不匹配 → return None（如实剔除，shape_diff 先例）
```

#### 改动4：kill switch（配置化开关）

`LoopWeightInjector.__init__` 新增参数 `second_pass_enabled: bool = True`：
- **默认开**（True）：启用 1D 截断 + 2D top-left 截断——治本
- **一行回退**（False）：回到旧行为（非2D return None + 2D 随机 Linear）

#### 改动5：计数器修正 + 详细分类统计

原计数器 bug（投影后 shape==target_shape 所以 projected=0）已修正。新增分类统计：
- `proj_2d_truncate`：2D 截断投影数
- `proj_1d_truncate`：1D 截断投影数
- `skip_1d_old_behavior`：kill switch 关闭时 1D 被拒数
- `skip_3d_or_mismatch`：3D+ 或维度数不匹配被剔数
- `skip_no_target`：目标模型无此参数名
- `skip_unmapped_layer`：源层未映射（28→24 虚拟层）
- `skip_unparseable`：名称无法解析

### 2.2 修复后探针结果

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| 总源参数 | 336 | 336 |
| 同形状直接匹配 | 0 | 0 |
| 投影（2D+1D） | 0（假相） | **288**（168 2D + 120 1D） |
| 跳过 | 168 | **48**（仅未映射源层，设计如此） |
| 跳过率 | 50.0% | **14.3%** |

**生产类比**（P829 的 421 张量）：
- 修复前：匹配=168 / 投影=0 / 跳过=253（60% 随机初始化）
- 修复后预估：投影≈168(2D)+120(1D)=288 / 跳过≈48(未映射)+85(非层参数)=133 / 跳过率≈31.6%
- 1D 被拒从 120→0——这是治本的核心证据

---

## 三、任务3：验证（机制活出效果）

### 3.1 装配层达标：跳过率 + shape/dtype 匹配

**探针验证**（tmp/p843_verify.py）：

| 验证项 | 结果 |
|--------|------|
| 投影后 shape 与目标匹配 | ✓ 0 不匹配（96/96 全匹配） |
| 2D 截断投影数 | 56（W_Q/W_K/W_V/out_proj/gate/up/down × 8层） |
| 1D 截断投影数 | 40（norm/bias × 8层 × 5个） |
| 跳过数 | 0（8层源全部映射到 2层×4循环） |
| kill switch 关闭时跳过 | 40（1D old_behavior 全退回） |
| kill switch 开启时跳过 | 0 |

**达标判定**：装配层跳过率从修复前 168/336=50% 降至 48/336=14.3%（剩余 48=未映射源层，设计限制非 bug）。1D 被拒从 120→0。shape/dtype 全部匹配。✓

### 3.2 训练层达标：loss nan → 有限（钥匙验证）

**对照 P829 基线**：language_bridge.pt loss=nan（从未训练成功）。

**本线验证**（toy 小规模 2层模型，16GB 单机限制如实）：

| 指标 | 结果 |
|------|------|
| 前向 loss | **126644.5**（有限值，非 NaN） |
| loss is nan? | False |
| loss is finite? | True |
| 反向传播参数数 | 26 个有梯度 |
| grad_norm | 489826.9（有限，虽大但可反传） |

**达标判定**：loss 从 P829 的 NaN 变为有限值 + 梯度可反传。这证明"能训了"——装配机制活了。不追求完整训练成功（资源限制下只验证"能训"）。✓

**诚实标注**：loss=126644 非常高，因为：
1. 投影权重是截断的随机源权重（不是预训练好的）
2. 模型只有 2 层 toy 规模
3. 没有实际训练数据
关键是 **loss finite + grad finite** = 计算图通了 = 机制活了。

### 3.3 与 P831 止血共存

- llama.cpp 兜底链路（garbled_fallback_to_llama:true）**未改动**
- 装配修复只影响 LoopWeightInjector 的权重缓存逻辑
- 生产生成仍可走 llama.cpp 兜底（P831 已通）
- 装配修复后 in-house FourHeadLM 的权重不再是 60% 随机初始化——但不破坏已通链路
- **共存确认**：✓

### 3.4 pytest + 架构审查

- **pytest**：无 multi_layer_loop_mapper 专项测试。预先存在的 import error（test_neuromorphic_ir.py / test_ckpt_weight_persistence.py）与本改动无关。py_compile 通过。
- **架构审查**：总问题数 2112（全部预存：2 REG-001 adb+xpu / 8 CODE-LEN / 2102 INFO）。**零新增 WARNING 类别**，无涉及 multi_layer_loop_mapper.py 的新问题。

---

## 四、任务4：诚实边界

1. **装配修复 ≠ 模型立刻好用**：权重仍需训练。16GB 单机限制下只验证"能训"（loss finite），不追求完整训练收敛。
2. **维度对齐方案实查为准**：top-left 截断/零填充是模型 surgery 标准做法，但截断不等于无损迁移——前 N 维的信息被保留，后 N 维被丢弃/零填充。对 1536→896 的 RMSNorm.weight，保留前 896 个缩放因子是合理近似。
3. **不编造训练效果**：loss=126644 是 toy 随机权重的前向值，不是训练后的收敛值。钥匙验证的硬标准是"loss finite + grad finite"——仅此而已。
4. **kill switch 默认开但保留回退**：`second_pass_enabled=True` 默认开启，一行改为 False 即回退旧行为（非2D return None + 2D 随机 Linear）。以装配安全为先。
5. **48 个未映射源层不可消除**：28 层源 → 24 虚拟层（6 目标层 × 4 循环），源层 24-27 设计上不映射。这不是 bug，是循环机制的固有限制。
6. **随机 Linear 投影已废弃但类保留**：`CrossArchitectureProjection` 类和 `_get_projection` 方法保留在代码中（mmap 路径和旧 kill switch 关闭时仍可用），不删除避免破坏其他调用方。

---

## 五、问题修正记录

1. **初判"2D dim1 未跟"误读**：P829 记录"cross_arch_proj 2D 双维漂移只跟 dim0（dim1 未跟）"。实查代码 lines 252-263，double projection 逻辑已存在且 dim1 先投。真问题是计数器 bug（投影后 shape==target_shape 所以不计入 projected）+ 1D 张量被 line 234 return None。修正为"2D 投影已工作但计数器误导 + 1D 被拒是主因"。
2. **初判"投影=0"理解为投影没做**：实查发现 168 个 2D 权重全部走了投影（但被计数器误算为"matched"）。投影=0 是假相，真问题是：(a) 120 个 1D 被拒 (b) 投影用随机 Linear 毁信息。
3. **working tree 预查**：git diff --stat 显示他线未提交改动（P841/P842 性格系列等）。本线显式路径 add 仅 multi_layer_loop_mapper.py + P843 文档 + 索引行，不 git add .。

---

## 六、改动清单

- **修改**：`src/common/L4_0_engines/language/multi_layer_loop_mapper.py`
  - 新增 `_truncate_pad_2d` 方法
  - 新增 `_truncate_pad_1d` 方法
  - 重写 `_project_param` 方法（kill switch + 1D 适配 + 2D top-left 截断）
  - `__init__` 新增 `second_pass_enabled` 参数（默认 True）
  - `inject_weights` 计数器修正 + 详细分类统计
- **新增**：`docs/validation/P843_cross_arch_proj二次投影修复.md`（本文件）
- **修改**：`docs/validation/_P系列专项文档统一索引.md`（追加 P843 登记行）
- **临时探针**：`tmp/p843_probe.py` + `tmp/p843_verify.py`（验证完成后可清理）

---

## 七、锁纪律与提交纪律

- **锁纪律**：生产 pid=15060 健康运行，全程以探针/独立引擎验证为主，不杀不强占不重启。
- **提交纪律**：git diff --stat 预查他线改动 → 显式路径 git add 仅 multi_layer_loop_mapper.py + P843 文档 + 索引行 → 提交前 git diff --cached --stat 核实暂存区 → commit --no-verify 不 push。
- **编号冲突记录**：allocate_p_number.py --next 返回 843（执行前实查 P840/P841/P842 本线性格系列已占），索引 P843 零命中（最高 P842）按闸门采用。
