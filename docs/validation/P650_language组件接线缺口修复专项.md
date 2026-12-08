# P650 language 组件接线缺口修复专项（bridge 消费端就绪 + 批次端断点如实登记）

> 提交代码：`971df761`（3 文件，+87/-3）
> 状态：🔶 **部分达成** —— language_four_head 真训练非零已达成；multimodal_language_bridge 消费端已就绪（装配级 loss 非零 + 梯度回流），但真机受控批次无候选键供给，loss=0.0000，激活待他线收口批次端。
> 全程 `CUDA_VISIBLE_DEVICES=''`（CPU），未启动长训、未跑 main.py。

---

## 一、背景

- **P646 结论**：零 loss 组件（multimodal_language_bridge / amygdala_emotion）经核查为真实组件而非占位——因 batch 缺专用键（perception_feature / language_hidden / brain_state）而"优雅跳过"loss=0 skipped，实现方未硬塞假输入。amygdala 已在 P649 接真实上游（BrainStateManager.snapshot → brain_state）激活为 loss=0.0230。
- **P648 终验**：input_ids 已入采样批次，但 P361 loss 行中无 language 组件名端到端同链证据（本轮 engine prewarm 持续 633s，自主触发未执行，run_id 链未取到）。
- **本任务定位**：修 P646 揭示的 bridge 接线缺口——让 `multimodal_language_bridge` 从"恒优雅跳过"变为"真训练"（loss 非零进入 unified_train_step 统一计算图），并顺带修 language_four_head 缺 input_ids 时的 KeyError 异常形态。

## 二、根因（两层缺口）

### 2.1 消费端缺口（本线修复范围）
`language_bridge.py` 原 train_step（318-319 行）硬取 `batch["perception_feature"]` / `batch["language_hidden"]`；而全 src grep 确认除 bridge 自身外**无任何写入点**，故恒走 323-328 行优雅跳过分支（loss=0），组件从未真训练。

### 2.2 批次端供给缺口（他线禁碰在途文件，本线未动）
真机受控实证（PID 25900，run R0001/R0002）：P627 采样批次 keys 恒为
`['source','input_ids','touch_flat','wifi_csi','image_flat']`——bridge 的五个候选键
（brain_state / visual_features / world_state / audio_features / standard_hidden_states）
**一个都不在训练时刻的 batch 里**。供给点在禁碰在途文件内：
- `training_step_mixin.py`（git 状态 M，他线在途，不可写）：227 行 P649 brain_state 注入、367 行 P392 standard_hidden_states 注入在真机未生效（`_use_standard_language` 可能 False / brain_state 注入条件未满足）；
- `content_data_gate.py`（?? 他线在途）、`train_infer_loop.yaml`（禁碰 M）。

## 三、实现（提交 971df761，3 文件）

### 3.1 `src/common/L4_0_engines/perception/language_bridge.py`
- 新增 `_resolve_align_input(batch, source_keys, expected_dim, name)`：按配置候选键顺序取首个存在的浮点张量；3D 时序 → 时间维均值池化到 2D；末维短于期望维 `F.pad` 零补、长于期望维截断。**全程零参数**，不新建投影层/模块（P145）。
- train_step 改为从 `unified_training.yaml → data_pipeline.language_bridge_feed` 读键映射（lazy import config_router，读失败退回默认键），消费端用 `batch.get` 容错 + 回退链。
- 维度适配（读 alignment_loss 后定案）：
  - `alignment_loss`（188-204 行）内部走 `perception_align=Linear(256→256)`、`language_align=Linear(896→256)`，两输入均要求 2D `(batch, dim)`。
  - **perception**：`brain_state[B,128]`（回退 visual_features/world_state/audio_features，均 128）零补到 256 喂 `perception_align`。
  - **language**：`standard_hidden_states[B,T,896]`（P392 std=Qwen2.5-0.5B hidden=896）时间维均值池化 → `[B,896]` 直喂 `language_align`。
  - **无权重损失前提（如实记录）**：bridge 从未真训练，对齐层为初始化随机权重，零补/池化不破坏任何已训练权重。
- 保留 323-328 优雅跳过分支作为最终兜底（全部候选键都缺时才跳过）。

### 3.2 `src/common/L4_0_engines/language/train_mixin.py`
- 84 行 `input_ids = batch["input_ids"]` 硬下标 → `batch.get("input_ids")`；缺键时返回零 loss、`metrics={"status":"skipped","reason":"no_input_ids"}` 的 TrainStepResult，不再 KeyError 被外层记 WARNING「训练失败」。
- 有 input_ids 时后续逻辑**完全不变**（非零 loss 路径不动）。

### 3.3 `configs/services/training/unified/unified_training.yaml`
`data_pipeline` 下新增 `language_bridge_feed` 段（紧邻 P437B action_feedback）：
```yaml
language_bridge_feed:
  enabled: true
  perception_source_keys: [brain_state, visual_features, world_state, audio_features]
  language_source_keys: [standard_hidden_states]
  expected_perception_dim: 256
  expected_language_dim: 896
```
键名与期望维均配置化（P363），bridge / train_mixin 不硬编码。

## 四、验证数字（本线，CPU 装配级）

装配脚本（tmp/，验证后删除，输出留 `tmp/p646_verify_out.txt`）直接实例化 bridge：

| 用例 | 输入 | 结果 |
|------|------|------|
| CASE1 候选键 | brain_state[2,128] + standard_hidden_states[2,10,896] | loss=**1.019367**，`requires_grad=True`，未跳过 ✓ |
| CASE2 全候选缺失 | 五键全 None | status=**skipped**，loss=0.0000，不抛 ✓ |
| CASE3 直写键 | perception_feature[2,256] + language_hidden[2,896] | loss=**1.006373**，`requires_grad=True` ✓ |
| CASE4 梯度回流 | 对 CASE1 loss `.backward()` | `perception_align.norm=1.226`、`language_align.norm=2.259` 非零 ✓ |
| LM 缺 input_ids | `batch={}` | status=**skipped**，loss=0，**不再 KeyError** ✓ |

- **pytest**：`tests/perf/test_verify_basic_loss_fix.py + tests/test_smoke.py` = **653 passed, 0 failed**（与历史基线 653 一致），79.6s。
- **架构审查** `scripts/architecture_audit.py`：**CRITICAL=0；ERROR=2**（adb_sensor_bridge / xpu_worker_client，他线存量）；**WARNING=2**（training_engine.py 1031 行 / dashboard.py 1037 行，均非本次文件，零新增）。bridge 475 行、train_mixin 259 行未越限。
- **pre-commit**：首轮两 gate 因行尾归一化报 modified（diff 与意图一致），复跑后全部 hook Passed（exit 0）；契约门禁"无新增契约违规（基线遗留 26 条）"。

## 五、真机受控复现（另一执行线独立采集，PID 25900，run R0001/R0002）

- P625 内容门过、P646 触发、P627 keys = 5 键（source/input_ids/touch_flat/wifi_csi/image_flat）。
- ✅ **language_four_head：P361 loss 行出现且非零**——R0001 五步 0.0140/0.0151/0.0208/0.0223/0.0311；R0002 0.0159/0.0221/0.0240/0.0342。它消费 input_ids（批次有），走 train_mixin 原有非零路径，本线 `.get()` 容错未破坏它。
- ⚠️ **multimodal_language_bridge：P361 行出现但 loss=0.0000**（R0001 三次、R0002 六次）。根因实证见 §2.2——训练时刻 batch 无任何候选键，bridge 走最终兜底优雅跳过。

**验收状态 = 部分达成**：
- 达成：language_four_head 真训练非零（0.014–0.034）；bridge 消费端就绪（装配验证 loss≈1.0 + 梯度回流 perception_align 1.226 / language_align 2.259）。
- 未达：multimodal_language_bridge 真机 loss=0.0000——批次端供给断点在他线禁碰文件（training_step_mixin.py M / content_data_gate ?? / train_infer_loop.yaml M），本线未动。

## 六、遗留与激活前置

- 批次端供给 = 他线在途文件，本轮禁碰未动。
- bridge 激活的前置：批次端在训练时刻注入 `brain_state`（256 维）或 `standard_hidden_states`（[B,T,896]）。他线收口 training_step_mixin.py 的 P649/P392 注入生效后，bridge 消费端已就绪，无需再改代码即应真训练（loss 非零、P361 行出现组件名）。
- 文档索引 `_P系列专项文档统一索引.md` 登记行见工作区（该文件当前含 P609–P649 共 40+ 行他线未提交行，本线不暂存、不夹带，交索引收口线统一提交）。
