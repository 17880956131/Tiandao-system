# P710 bridge 训练实化核查——权重不演化根因

> 作者：AI 代理（组织者整合成稿）｜ 日期：2026-10-14
> 文档溯源：证据全部为代码实读+持久日志直读（logs\tiandao.log），非推断。
> 前置：P709 裁定②成立（bridge 权重未演化、loss 移动=值响应）；本专项追查"为什么权重不演化"。

## 0. 摘要（决定性根因）

**S27/S28 boot 的统一优化器构建失败——`self.optimizer=None` → train_component_step 的 backward/step 块整体跳过 → 该 boot 无任何梯度训练。**

| 证据 | 值 |
|------|-----|
| 优化器构建告警 | `15:10:12 [WARNING] [UnifiedOpt] 没有注册任何参数组，无法构建优化器`（全日志唯一一次） |
| 构建成功行 | 「[P361] 统一优化器已构建」「[P366] 已注册 N 个优化器组」**全日志不存在** |
| backward/step 门控 | `whole_brain_component_mixin.py` L484 `if self.optimizer is not None:` → None 时跳过 zero_grad/backward/step（L484-554 整块） |
| grad_ok 口径 | `train_inference_loop_engine.py` 落盘行 grad_ok 统计的是 `requires_grad` 参数数（**非实际梯度**），"grad_ok=1746" 未证明 backward 发生 |
| Δ=19 投影键来源 | 参数扩散（P481/P702，diffusion_interval=5，L518 `global_step % 5 == 0` 触发）写入弱区域/投影层——**非梯度演化** |

## 1. 四因归因（逐项代码证据）

| 因 | 判定 | 证据 |
|----|------|------|
| a) loss 无梯度路径（detach/标量） | ❌ 排除 | `language_bridge.py` train_step@342：align_loss（L199-204 perception_align/language_align 投影+余弦）+gate_loss（L304 用 self.prefix_gate）全可微分，无 detach；skip 路径（L384 `torch.tensor(0.0)`）仅输入缺失时返回 |
| b) 参数未入优化器（注册缺失） | ✅ **主因（机制层）** | P366 注册块（training_step_mixin.py L106-136）遍历 `_trainable_components` 调 `register_group_from_config`——但构建时 `_optimizer_groups` 为空（告警实证）；注册失败异常被 L123-124 debug 级静默（日志文件无 debug）——**注册环节实际产出 0 组**；精确异常点待捕获（见 §4 修复建议 1） |
| c) 调用的是 e2e 而非 train_step | ❌ 排除 | 日志实证：`15:14:04~15:18:55 [P361] 组件 multimodal_language_bridge 训练成功, loss=2.1430→2.1609→2.1403`（5 步）——P361 循环（training_step_mixin L400-422）确调 `train_component_step`→train_step；显示 loss 即其 train_step 返回 |
| d) 值仍未真实 | ❌ 排除 | train_step 走 P646 键解析活跃路径（非 skip=0.0），loss 随批次变化——值已到达；且 P709 已证"值响应" |

**主因 = b（注册产出 0 组→优化器未构建→无 backward/step）**；a/c/d 静态+实证排除。

## 2. 结构性结论（重新定性近三轮"训练"证据）

| 现象 | 新定性 |
|------|--------|
| bridge/four_head/language_four_head loss 移动（S21-S28） | **纯值响应**：train_step 计算 loss 展示，无 backward——批次变化驱动数值变化，非权重演化 |
| 写盘 components=80 params=1746 grad_ok=1746 | 参数值写盘（requires_grad 计数=1746 系口径误导）；无梯度证据 |
| gen_005/008/009 Δ（17/21/19 投影键） | **参数扩散写盘**（P481/P702 diffusion_interval=5），非梯度训练产物 |
| bridge chunk 4 恒未变（P709） | 无优化器→无 step→参数仅受扩散影响；扩散目标=投影/弱区域，未触 bridge |

**对主线的影响**：P705-P709 的"训练覆盖面扩展"实证闭环需修正——**注册+值响应+扩散写盘已达成，梯度训练层在 S27/S28 boot 实际未发生**；grad_ok 统计口径应改（见 §4）。

## 3. 修复建议（架构级，留用户拍板后实施）

1. **修 P366 注册路径（主修复）**：捕获注册异常实况——组件对象形态核查（nn.Module vs 包装/代理，register_optimizer_group L73 `hasattr(params,'parameters')` 不满足时 `for p in params` 迭代组件对象可能 TypeError→L123 debug 静默）；修复 register_group_from_config 对"实现 get_trainable_params 但非 nn.Module"组件的参数提取；修复后 boot 实证 [P366] 注册组数=组件数+[P361] 构建成功
2. **grad_ok 口径诚实化**：落盘行 grad_ok 改为统计 `.grad is not None` 的实际梯度参数数（或改名 requires_grad_count）——避免"训练发生"误读
3. **loss 显示语义标注**：优化器未构建时 [P361] 行标注"值响应（optimizer=None）"或直接 WARNING 中断；训练循环在无优化器状态不应表现为"训练成功"
4. **bridge 训练实化（预期验证）**：优化器修复后 bridge 参数（chunk 4）应随梯度演化——下一轮 gen_010 Δ 预期含 bridge 键（perception_to_prefix/prefix_gate/perception_align/language_align）

## 4. 未决

- P366 注册失败的精确异常（debug 静默）未捕获——需一轮 boot 开启 debug/直打异常定位（修复建议 1 的前置动作）
- 前几轮（S21-S26 等）是否同样无优化器：当前日志仅 S27/S28 窗口，历史轮日志已滚动覆盖，无法回溯——按 Δ 键模式一致性（全部投影键）推断同态，如实标注

## 5. 结论

- **根因确定**：优化器未构建（注册产出 0 组）→ 无 backward/step → 无梯度训练
- **近三轮"训练"证据重新定性**：值响应+扩散写盘，非梯度演化
- **修复面明确**：P366 注册路径 + grad_ok 口径 + 显示语义——实施留用户拍板
