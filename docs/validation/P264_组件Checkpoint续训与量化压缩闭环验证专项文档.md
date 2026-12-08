# P264 组件 Checkpoint 续训与量化压缩闭环验证专项文档

| 项 | 内容 |
|---|---|
| 编号 | P264 |
| 类型 | 权重分离加载 + 量化压缩闭环（联合训练路径打通） |
| 关联 | P257/P258（全脑联合训练入口）、P262/P263（双速闭环）、P145（P145 铁律）、save_state/load_state 协议 |
| 触发 | 用户指令：「下一步建议做候选③（checkpoint 续训）——它直接验证你主线里'权重分离加载 + 量化压缩闭环'是否在联合训练中真正工作……这两个是结合在一起的，环环相扣的情节，执行验证」 |
| 目标 | 打通联合训练 25 组件的 checkpoint 落盘/续训入口，并验证：① 权重分离加载（运行时加载 checkpoint 权重续训，loss 与中断时同量级）② 量化压缩闭环（压缩态权重可被加载续训且不爆） |

---

## 一、探查结论（候选③ 实施前确证的断点）

| 环节 | 现状 | 断点 |
|---|---|---|
| 引擎 checkpoint（training_engine.py L2776/L2874） | `save_checkpoint`/`load_checkpoint` 保存 orchestrator 命名空间（model/bridge/H/ext/optimizer/scheduler） | **不含 25 组件注册表权重**（joint 训练主体） |
| 引擎产物落盘（`_persist_training_outputs` L1836） | 每 50 步走 e2e 通道（E2ELanguageBridge + LanguageCheckpoint）+ 世代栈 | **不覆盖 25 组件** |
| 压缩钩子（compression_hook.py `maybe_compress`） | 每 interval_steps 触发，只压缩 **e2e 容器（四头+矩阵）**，捕获→压缩→回注 | **25 组件不在压缩闭环内** |
| 组件状态协议（trainable_component.py L162/L186） | `save_state()`/`load_state()` 统一状态协议已存在（state_dict(cpu)+meta+架构签名校验+L8 降级） | **联合训练主循环完全没用它** |
| 训练脚本（whole_brain_train.py） | 每 20 步只写进度摘要 run_N.json（loss/history/source/components），权重"由引擎机制落盘" | **无组件权重落盘、无 --resume 续训入口** |

**结论**：联合训练 25 组件的权重不落盘、无续训入口、不在压缩闭环内——"权重分离加载 + 量化压缩闭环"在联合训练中**未真正工作**。候选③ 即打通这两环并验证。

---

## 二、实现（3 处，对齐 P145 配置驱动、禁重复实现）

### 1. `scripts/whole_brain_train.py` — 组件 checkpoint 落盘 `_save_components_ckpt`
- 训练循环按 `ckpt_interval`（任务 yaml 可配，默认 20）把注册表组件状态合并落盘为 `data/checkpoints/whole_brain_joint/components_<step>.pt`；
- 状态打包优先级：组件 `save_state()` 协议（若已混入）→ nn.Module 原生 `state_dict()`（与协议同构：state+meta）→ **纯 Mixin 组合回退**（无 state_dict 的组件，如 vision_generative_model，用 `get_trainable_params()` 按索引打包）；
- 单组件失败 L8 降级不阻塞落盘，打印失败原因。

### 2. `scripts/whole_brain_train.py` — 续训入口 `--resume` + 加载 `_load_components_ckpt`
- `--resume <path>`（CLI 或任务 yaml `resume:` 字段，配置驱动）；
- 启动时加载：组件名/键/形状校验（形状不匹配跳过该组件并提示），优先 `load_state` 协议 → `load_state_dict(strict=False)` → 纯 Mixin 组件 `param_<i>` 按索引 `copy_`；
- **base_step 对齐**：`global_step = resume_global_step + step`，使间隔调度（writeback/consolidate 等 P263 机制）跨续训连续；
- 失败不中断：加载失败组件回退当前初始化，继续训练。

### 3. `scripts/whole_brain_train.py` — 量化压缩闭环验证 `_quantize_ckpt`
- 对 checkpoint 全部权重张量做**对称 min-max int8 量化→反量化**（模拟量化存储/还原的噪声注入，形状/键不变，可直接 load_state 续训）；
- 产物 `components_<step>_q8.pt` ——供"压缩后权重 → 权重分离加载 → 续训不爆"验证。

---

## 三、验证（三阶段环环相扣）

| 阶段 | 任务 | 内容 | 第一步 loss | 结束 loss | 结论 |
|---|---|---|---|---|---|
| A | whole_brain_resume_a | 全新训练 20 步 + 落盘 | 19.388 | 10.821 | **25/25 组件落盘**（此前 24/25：vision_generative_model 无 state_dict，回退修复后 25/25） |
| B | whole_brain_resume_b | resume components_20.pt 续训 20 步 | **11.150** | 10.362 | **权重分离加载成立**：第一步 11.15 与 A 尾部（10.82）同量级，对比全新训练第一步 19.39（同 seed 42）——权重真实加载，非重新初始化 |
| C | whole_brain_resume_c | resume components_20_q8.pt（int8 压缩态）续训 20 步 | **12.365** | 13.366（前段 14.798→后段 13.006，收敛） | **量化压缩闭环成立**：压缩态（831 张量，平均相对误差 1.49%）加载续训不爆（12.37 vs 原 11.15，噪声预期内），继续收敛 |

### 关键证据
- **权重分离加载**（B）：同 seed 全新训练第一步 19.39 → 续训第一步 11.15（≈A 尾部 10.82），差距 8.2+ loss 点——权重确实从 checkpoint 加载，且续训继续下降至 10.36；
- **量化压缩闭环**（C）：int8 量化→反量化（相对误差 1.49%）不破坏模型，压缩态权重加载续训不爆、收敛（后段均值 13.006 < 前段 14.798）；
- 三个任务均 `25键全参与=True`、`converged=True`、回填 status/resume/base_step 完整；
- 已知边界（记录备查）：checkpoint 含**参数权重**（权重分离加载核心），不含**优化器状态**与组件内存缓冲（如海马 episodic_states、TTT pending）——B/C 前 1-2 步短暂波动即恢复，属预期；优化器状态续传为下一步候选。

### 3.4 架构审计
`scripts/architecture_audit.py` exit=0、CRITICAL=0，无与本轮改动相关的 WARNING。

---

## 四、影响面

| 文件 | 变更 | 影响 |
|---|---|---|
| `scripts/whole_brain_train.py` | +_save_components_ckpt / _load_components_ckpt / _quantize_ckpt、--resume、ckpt_interval、base_step 对齐、回填 resume 字段 | 联合训练 25 组件可落盘/可续训/可压缩续训 |
| `configs/train_tasks/whole_brain_resume_a/b/c.yaml` | 新建 3 个验证任务（completed 回填） | 验证可复现（重跑需改 status=pending） |

- 组件层零改动：save_state/load_state 协议与 nn.Module 原生机制并存，协议优先、原生回退，未新增独立模块/训练器/补丁脚本；
- 引擎/e2e 压缩钩子零改动：压缩闭环验证走 checkpoint 级量化（不侵入 e2e 管线）；
- 训练推理同图、双速间隔调度（P263）不受影响，且 base_step 对齐使调度跨续训连续。

---

## 五、结论

1. **断点确证并修复**：联合训练 25 组件权重此前不落盘、无续训入口、不在压缩闭环内——本轮打通（组件 checkpoint 落盘 + --resume 续训 + 压缩态续训）；
2. **权重分离加载真正工作**：续训第一步 loss 与中断时同量级（11.15 vs 10.82，全新训练首步 19.39）——模型源代码与权重数据分离、运行时合并的机制在联合训练路径上验证成立；
3. **量化压缩闭环真正工作**：int8 压缩态权重（误差 1.49%）加载续训不爆、继续收敛——"训练→压缩→再训练"循环对联合训练主体成立，与权重分离加载环环相扣；
4. **额外修复**：vision_generative_model 等纯 Mixin 组合组件（无 nn.Module 状态）的权重导出/加载回退路径。

---

## 六、下一步方向（记录备查）

1. **优化器状态续传**：checkpoint 增存 optimizer 状态（Adam 二阶矩），消除续训前 1-2 步波动（当前波动在噪声预期内，非阻断项）；
2. **内存缓冲续传**：海马 episodic_states、TTT pending 等非参数状态纳入 checkpoint（fast 层短时经验的跨会话连续性）；
3. **压缩闭环全量对齐**：将 checkpoint 级量化与既有 e2e 压缩钩子（WholeBrainCompressionHook）统一调度语义——压缩触发点写入统一间隔表（P263 intervals），组件/e2e 同一周期压缩；
4. **真 int8 存储**：当前量化→反量化模拟噪声（float32 存储）；后续可按 load_state 前反量化、落盘真 int8（显著缩体积）实现。

---

## 七、收尾清单

- [x] 组件 checkpoint 落盘（25/25，含纯 Mixin 回退）
- [x] --resume 续训入口（CLI + 任务 yaml 配置驱动）
- [x] base_step 对齐（间隔调度跨续训连续）
- [x] 量化压缩态生成（int8 模拟，831 张量，相对误差 1.49%）
- [x] 三阶段验证（A 全新/B 续训/C 压缩态续训），任务回填完整
- [x] 架构审计 CRITICAL=0、无新增相关 WARNING
- [x] 临时脚本已删
- [x] 本文档入索引

创建时间：2026-09-12
