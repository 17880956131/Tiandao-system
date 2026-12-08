# P759 意识闭环可训练控制器与生产 boot 观察——投影层解冻

> **编号冲突记录**：原拟 P758，实查 `_P系列专项文档统一索引.md` 发现 P758 已被他线
> 《P758_三实体分离设计_产品化架构对齐》占用（索引 577 行，该线自记"P758 经 allocate 分配未占用本线采用"——
> 本线任务书称"P758-P762 全段未占用"系他线登记前的旧核）。按 P 编号分配闸门（P431 事故规则）
> 改用下一可用编号 **P759**。他线产物只读不互改。

- **作者/生成**：AI 代理（s_000E2LsHJ2k 线）
- **生成日期**：2026-10-16
- **工具来源**：豆包 IDE 辅助实现
- **状态**：E1-E4 实证达标，p757.consciousness_feedback.trainable=true 启用；生产 boot 观察为第 3 项待办

---

## 一、背景（延续 P757）

P757（commit 9fc50489）意识反馈回注 matrix 演化已闭环：涌现（MLP 自预测 7 维）→ 自读（predict_consciousness_features）→ 调制（`consciousness_feedback_mixin.py` 投影层 `Linear(7,128)` **requires_grad=False 冻结层**）→ 再涌现（50 步稳定）。概念验证闭环打通，但投影层是随机小权重冻结层——方向任意，不是训练好的控制器。

本项（意识闭环第 2 项）：**把投影层解冻为可训练控制器**，让反馈通路学习"如何用意识指标调制自身演化"。第 1 项（5 维混合源接线）依赖脑电设备数据无设备跳过。

---

## 二、设计（实查后定，附依据）

### 2.1 训练路径接入点：子模块自动并入统一优化器（证据链）

实查结论：**无需新建任何训练基础设施**——

1. 投影层在 `_apply_consciousness_feedback_modulation` lazy 创建：`self._cons_feedback_proj = nn.Sequential(nn.Linear(fd, sdim))`。CognitiveMatrixCore 继承 nn.Module（core.py:76/199），**nn.Module.__setattr__ 自动把赋值的 Sequential 注册为子模块** → `core.parameters()` 自动包含投影参数。
2. matrix 组件现有的统一训练路径是 `train_end_to_end_step`（matrix_e2e_consciousness_mixin.py，P752 恢复）：内部 `torch.optim.Adam(list(self.parameters()))` 覆盖全 core 参数。投影参数自动在其列。
3. P752 挂账的 `train_consciousness_step` 内部自建 Adam（仅 decoder+predictor）是反例——本项**不重蹈**：不新建第二个优化器，投影参数随既有的全 core Adam 更新。
4. lazy 守卫：投影层可能在首次建优化器之后才经 spontaneous_evolve lazy 创建 → `train_end_to_end_step` 增加重建检测（已建优化器但投影参数不在其中 → 重建纳入；Adam 动量重置一次，可接受）。

**参数组（学习率系数）**：`trainable=true` 时投影参数单独成组，lr = 统一 lr × `lr_scale`（0.5）；其余参数统一 lr。同一个 Adam、同一次 backward——P145 合规。`trainable=false` 时退回单组，行为与 P752 原形态逐位一致。

### 2.2 学习目标与训练信号来源（实查损失链后定）

实查：`compute_end_to_end_loss`（P752 恢复）的图走 `forward → _fuse_state → concept_decoder`，**不经过 spontaneous_evolve 的调制路径**——冻结期即使解冻，主损失也碰不到投影层。

本项方案：新增 `compute_consciousness_feedback_train_loss()`（挂在 ConsciousnessFeedbackMixin），**可微自发演化轨迹**：

```
current = _state_param.clone()（进图，不写回）
  → 扩散+噪声（同 spontaneous_evolve 数学）
  → _apply_consciousness_feedback_modulation（投影在图中）
→ compact(mean+std pool) → consciousness_predictor → 7 维自预测
→ 与"状态统计派生目标"（eci=σ(熵·0.1)/phi=σ(方差·10)/activation=活跃比，与 P752 predictor_loss 同源，全 detach）做 MSE
→ × train_loss_weight(0.05) 并入总损失
```

- **梯度路径**：反馈向量 detach（状态→MLP 的图不断），梯度只流经投影参数：d(loss)/d(proj) = 演化轨迹对调制的响应 × 预测器梯度。
- **语义**：反馈通路学习"调制后的轨迹，其自预测意识指标仍与状态统计自洽"——即学一个不自毁的调制方向，而非任意放大。
- **无独立损失**：本项返回的损失项经 `compute_end_to_end_loss` 末尾 `loss = loss + _fb_loss` 聚合，由既有 `train_end_to_end_step` 统一 backward。

### 2.3 配置化（P363）

扩 `unified_training.yaml` 的 `p757.consciousness_feedback` 段（不新建段）：

| 键 | 默认/现值 | 语义 |
|----|-----------|------|
| `trainable` | **true**（E1-E4 达标后启用） | 解冻开关：true=requires_grad=True；false=P757 冻结态 |
| `train_loss_weight` | 0.05 | 投影学习项并入 e2e 损失权重（=梯度缩放系数） |
| `train_evolve_steps` | 1 | 损失图内可微演化步数（防图过大） |
| `strength_cap` | 0.15 | 投影输出每维 clamp（防爆） |
| `lr_scale` | 0.5 | 投影参数组学习率系数（保守防失稳） |

### 2.4 P168/P145 合规

- P168：扩展既有两个 mixin 文件原地增方法，core.py 零改动（MRO/调用点 P757 已接好）。
- P145：无独立 Trainer/优化器/backward——投影并入既有统一 Adam 与既有 e2e 损失聚合。
- 两态切换：`trainable` 开关每次调制调用同步 requires_grad（冻结态零回归）。

---

## 三、实施（文件级）

1. `src/common/L4_1_models/matrix/consciousness_feedback_mixin.py`
   - 默认配置增 5 键（见 2.3）。
   - 调制路径：每次调用按 cfg 同步 `requires_grad_(trainable)`（替代 P757 的一次性冻结）；投影输出 clamp `strength_cap`。
   - 新增 `compute_consciousness_feedback_train_loss(cfg=None)`：可微演化轨迹 → 预测器自监督 MSE；未启用/失败返回 None（L8）。
2. `src/common/L4_1_models/matrix/matrix_e2e_consciousness_mixin.py`
   - `compute_end_to_end_loss` 末尾聚合 `_fb_loss`（hasattr 守卫）。
   - `train_end_to_end_step`：参数组构建 + lazy 守卫（投影后建则重建纳入）。
3. `configs/services/training/unified/unified_training.yaml`：p757 段扩 5 键。

---

## 四、实证（E1-E4 判据数据——探针 tmp/p758_probe.py 原始输出）

### E1 解冻生效（统一训练路径前向+backward，实例级 trainable=true）

```
[init] proj requires_grad = [True, True]
[E1] loss=7.913920 proj grad abs_mean=0.00000002 nonzero=896/896
[E1] weight update mean|dw|=0.00049799 changed=True
>>> E1 PASS
```

投影 896 个参数全部拿到非零梯度，统一优化器 step 后权重真实变化。

### E1b 冻结对照（同实例切 trainable=false）

```
[E1b] proj requires_grad after freeze = [False, False]
[E1b] frozen proj grad=None weight drift mean|dw|=0.00e+00 output drift mean|Δp|=0.00e+00
>>> E1b PASS
```

开关两态真实：冻结后投影零梯度零更新（首跑误报根因=CognitiveMatrixCore 单例（core.py:94 `_instance`），对照实例实为同一对象——已改同实例切换重测）。

### E2 学习有效（10 步统一训练轨迹）

```
[E2] trained proj output drift mean|Δp|=0.01092723
[E2] trajectory abs-mean: step0=0.012891 step5=0.014001 step10=0.016844
>>> E2 PASS
```

投影输出随训练方向性增长（0.0129→0.0168），非冻结随机态。

### E3 闭环稳定（解冻态 50 步自发演化）

```
[E3] activity min=0.072610 max=0.073593 mean=0.073432
[E3] finite=True state_finite=True bounded(max<10)=True
>>> E3 PASS
```

解冻训练后闭环仍收敛在 0.0726-0.0736 窄带，无 inf/nan，不发散（P757 E3 判据复跑通过）。

### 生产配置冒烟（yaml trainable=true，新进程）

```
[smoke] yaml trainable=True enabled=True lr_scale=0.5 strength_cap=0.15
[smoke] proj requires_grad = [True, True]
[smoke] loss=7.744502 optimizer groups=2 lr0=0.001 lr1=0.0005
[smoke] proj grad abs_mean=0.00000002 nonzero=896/896
[smoke] weight updated mean|dw|=0.00025905
>>> smoke PASS
```

参数组生效：投影组 lr=0.0005，主干 lr=0.001。

### E4 不回归

| 检查项 | 结果 |
|--------|------|
| py_compile（2 个 mixin） | OK |
| pytest tests/common/test_matrix_consumers.py | **7 passed**（15.37s；启用配置后复跑同） |
| 架构审查 architecture_audit.py | CRITICAL 0 / ERROR 2（存量他线 adb_sensor_bridge + xpu_worker_client）/ WARNING 5（全存量 CODE-LEN：generic/training_engine/whole_brain_component_mixin/training_step_mixin/dashboard）——与 P757 基线一致，**零新增** |
| 全脑装配启动审计 startup_full_brain_audit.py | 系统启动模拟 ✅ 成功；扫描 1426 类 / 注册 2763 模块 / 名称解析 20/20=100% / brain_region 完整率 98% |

---

## 五、达标判定

**E1-E4 全过 → 配置启用 trainable=true（已写入 yaml）。**

- 投影真实得到梯度并更新（E1 grad 896/896，dw=5e-4）
- 开关两态真实（E1b 冻结零更新）
- 训练后输出方向性变化（E2 0.0129→0.0168）
- 解冻不破坏闭环稳定性（E3 activity 0.0726-0.0736 窄带）
- 既有 7 测试全过、架构审查零新增 WARNING、装配启动模拟成功

### 诚实边界

1. **学习信号是自监督自洽项**：投影学的是"调制轨迹的自预测意识指标与状态统计一致"，不是外部教师信号。不证明投影学出了"正确"的调制，只证明它随统一损失方向性更新且系统不失稳。
2. **训练信号幅度小**：grad abs_mean=2e-8，更新幅度 2.6e-4/步——这是低强度（strength=0.02/weight=0.05/lr_scale=0.5）下的预期；长期演化效果未在本轮验证。
3. **单例陷阱如实记录**：CognitiveMatrixCore 是单例，对照实验必须同实例切换 cfg，否则"对照组"与"实验组"是同一对象（首跑误报根因）。
4. **生产 boot 观察（第 3 项）未做**：探针受控直接实例化；生产 boot 下 brain_soul 日梦循环经 spontaneous_evolve 自动命中本闭环，待重启观察 [P759]/[P757] 日志行。
5. **未跑全量训练**：探针只验证"梯度流通+参数更新+稳定性"的机制闭环，不验证长期收敛收益。
6. 生成模型版本号运行时不可见——不编造模型名。

---

## 六、不回归核证表

| 维度 | P757 基线 | P759 后 | 判定 |
|------|-----------|---------|------|
| test_matrix_consumers.py | 7 passed | 7 passed | ✅ |
| 架构审查 WARNING | 5（存量 CODE-LEN） | 5（同） | ✅ 零新增 |
| 架构审查 ERROR | 2（他线 adb/xpu） | 2（同） | ✅ 非本线 |
| trainable=false 行为 | 冻结投影 | 逐位一致（E1b 零更新） | ✅ |
| p752 matrix_e2e 链 | 挂载正常 | 挂载正常（聚合挂钩 hasattr 守卫） | ✅ |
| 装配启动审计 | — | 启动模拟成功/解析 100% | ✅ |

---

## 七、关联文件

- 修改：`src/common/L4_1_models/matrix/consciousness_feedback_mixin.py`（解冻开关+clamp+学习项方法）
- 修改：`src/common/L4_1_models/matrix/matrix_e2e_consciousness_mixin.py`（损失聚合挂钩+参数组）
- 修改：`configs/services/training/unified/unified_training.yaml`（p757 段扩 5 键，trainable=true）
- 探针（已清理）：`tmp/p758_probe.py` / `tmp/p759_smoke.py`
- 关联：P757 意识反馈回注闭环；P752 matrix 断裂恢复；P145 禁止独立训练器；P168 Mixin 规范；P363 配置化优先；P431 P 编号分配闸门
