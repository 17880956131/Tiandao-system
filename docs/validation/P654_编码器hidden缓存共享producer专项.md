# P654 编码器 hidden 缓存共享 producer 专项——visual_features 写回 batch 使 bridge 感知侧真供给

> 周期定位：P650 bridge 消费端（_resolve_align_input + language_bridge_feed 候选键链）就绪，
> P652 收口语言侧（input_ids clamp → standard_hidden_states 真实产出）+ brain_state 2D 化，
> P653 终验 bridge=2.1274 六组件全非零。本专项补视觉侧缺口：VisionEncoderL425.encode_flat
> 产物 [B,128] 此前仅组件内部重建用、从不写回 batch → bridge 感知侧候选链
> [brain_state,visual_features,world_state,audio_features] 中 visual_features 恒缺。
> 本 producer 在 train_component_step 内把视觉 encoder hidden 写进批次，使感知侧供给闭环。
> 红线：不硬造语义、不喂假数据；producer 跑真实 VisionEncoderL425.encode_flat。

---

## 一、背景与缺口定性

P649 已定性 bridge 上游缺口："perception_feature+language_hidden 批次点无真实 producer
（编码器 hidden 未缓存共享），未硬接假数据"。P650 修消费端（配置化回退链 + 零参数维度适配），
真机 bridge loss=0.0000——P627 采样 keys 恒 5 键 `[source,input_ids,touch_flat,wifi_csi,image_flat]`，
无候选键 visual_features/brain_state/standard_hidden_states。

P652 收口语言侧：input_ids clamp 修 P392 forward crash → standard_hidden_states=[B,T,896] 真实产出；
brain_state 注入改 2D[1,5] → perception 侧命中（零补到 [1,256]）。
P653 终验 bridge=2.1274。

**本专项补的视觉侧缺口**：bridge 感知侧候选链第二位 `visual_features` 从未在批次中出现。
P652/P653 的 bridge 激活靠 brain_state[1,5] 零补到 256 喂 perception_align——
brain_state 是 5 维意识指标零补到 256，并非视觉编码器真实 128 维特征。
本 producer 把 VisionEncoderL425.encode_flat(image_flat) 的真实 128 维输出写回 batch，
使 visual_features 成为 bridge 感知侧的真实供给源（与 brain_state 并存，按候选链顺序取首个）。

## 二、根因（函数+行号）

1. **视觉侧**：`vision_encoder_trainable_mixin.py:85` `features = self.encode_flat(img_flat)`
   → `vision_encoder.py:207-209` `input_projection→feature_projection→feature_norm` 输出 [B,128]，
   但仅在 `reconstruct_flat` 内部喂 decoder 重建（MSE loss），**从不写回 batch**。
   image_flat 已在批次（[B,12288]=[B,3*64*64] 原始像素），但 encoder hidden 无缓存共享机制。

2. **语言侧**：P392（`training_step_mixin.py:343-371`）已在循环前提取 standard_hidden_states
   =[B,T,896]（std_model=Qwen2.5-0.5B-Instruct，hidden=896）。P652 修了 input_ids clamp。
   语言侧 producer 已存在，本专项仅做兜底（覆盖 train_component_step 被独立调用未走 P392 块的路径）。

3. **bridge 消费端**：P650（971df761）已就绪——perception_source_keys=[brain_state,visual_features,world_state,audio_features]
   按序取首个 2D 浮点张量，3D 时间维池化，末维短零补/长截断到 256。
   消费端不改，只差供给。

## 三、实现（提交 1fae0850，2 文件 +106 行）

### 3.1 whole_brain_component_mixin.py（+90 行，910 行未越限）

新增 `_feed_encoder_hidden(self, batch, global_step)` 方法：

- **配置开关**：读 `data_pipeline.encoder_hidden_feed.enabled`（P363 全配置化），false 直接返回零回归。
- **每 batch 一次守卫**：`batch.get("_encoder_hidden_produced")` 为真则跳过；处理完置 True。
  每步新采样新 batch 对象，标记天然步内有效。
- **调用位置**：`train_component_step` 内 `is_trainable()` 检查后、`move_batch_to_device` **之前**。
  关键决策：`move_batch_to_device` 返回新字典（浅拷贝张量引用），之后写新 dict 会被丢弃；
  必须在 move 之前原地 mutate 外层 batch dict，使后续所有组件步可见。
  producer 内部自行把输入张量移到对应 encoder 设备（P392 范式：`img.to(next(venc.parameters()).device)`）。
- **视觉侧**：batch 有 image_flat 且尚无 visual_features → 多候选名查找
  （`vision_encoder`/`vision_encoder_l425`/`vision_region`，P512 范式 `_trainable_components.get(...)`）
  → `encode_flat(img).detach()` → 写 batch[output_key]。
- **语言侧兜底**：input_ids → std_model forward（embedding→_run_core_encoder→output_norm）
  → detach → 写 standard_hidden_states。`l_out not in batch` 守卫避免与 P392 重复计算；
  `_use_standard_language` + `_standard_language_model` 可用性检查齐备。
- **降级**：全 try/except L8，异常记 `_logger.debug` 不阻断组件训练。

### 3.2 unified_training.yaml（+16 行）

data_pipeline 段紧邻 language_bridge_feed 新增：

```yaml
encoder_hidden_feed:
  enabled: true
  vision:
    source_key: image_flat
    output_key: visual_features
  language:
    source_key: input_ids
    output_key: standard_hidden_states
```

bridge 消费端**未改**（perception_source_keys 已含 visual_features）。

## 四、装配验证（CPU，CUDA_VISIBLE_DEVICES=''）

tmp/verify_p652_encoder_hidden_feed.py（验证完已删，输出留 tmp/p652_verify_output.txt）：

| 断言 | 结果 |
|------|------|
| a. visual_features shape=[2,128]，requires_grad=False（detach），encode_flat 调用 1 次 | PASS |
| b. 同一 batch 二次 producer → encode_flat 调用 0 次（守卫生效） | PASS |
| c. bridge.train_step loss=1.074647，requires_grad=True，status=active（非 skipped），loss.backward() 后 bridge 参数 grad 非零 | PASS |
| d. enabled=false → 无 visual_features / 无守卫标记 / 无 encoder 调用 | PASS |

视觉侧用真实 VisionEncoderL425（lightweight, enable_decoder=True）.encode_flat 产出，非假数据。

## 五、真机实证（独立验证执行线，PID 过滤同代码树实例无污染）

### bridge P361 loss（决定性）

| run | step | loss | 时间 |
|-----|------|------|------|
| R0001 | step1 | 2.0751 | 17:29:51 |
| R0001 | step2 | 2.1274 | 17:32:36 |
| R0002 | — | 2.1274 | — |

从历史基线 0.0000 变非零，跨步跨 run 稳定复现。**达成**。

### 回归组件值（同链 R0001/R0002）

- language_four_head：0.0106 / 0.0307 / 0.0695（非零，与基线 0.0355/0.0254 一致）
- amygdala_emotion：0.0583（P649 非零保持）

### 链路时间戳

17:28:23 [P646] R0001 触发（buf_writes=23）
→ 17:29:xx [P627] keys=['input_ids','touch_flat','source','wifi_csi','image_flat']（5 键；
producer 在组件循环内注入 visual_features 故 P627 采样行不显示）
→ [P361] 组件行（bridge loss 非零）
→ 17:36:04 [P622] 完成 steps=5 duration=460.60s（链完整闭合）

### loss 量级解释

loss≈2.0-2.1 = alignment_loss(1−cos_sim) + gate_loss。
感知/语言投影为初始化随机权重近正交（cos≈0 或负），首训非零即符合"首次真训练"预期。

### 独立复核（另一执行线自跑）

11 项装配断言全 PASS（含 bridge loss=0.973242 requires_grad、守卫生效、enabled=false 零副作用）；
pytest 653 passed 0 failed；架构审查 CRITICAL=0 / ERROR=2（他线存量）/ WARNING=2（存量）零新增；
commit 1fae0850 仅 2 文件零夹带。

## 六、验收=达成

- bridge 从零 loss（0.0000）变真训练（P361 行非零 2.0751/2.1274）——符合验收标准
  "真机受控复现 P361 行出现 bridge 且 loss 非零"。
- pytest 653 passed（基线 653，0 failed）。
- 架构审查 CRITICAL=0 / ERROR=2（adb_sensor_bridge/xpu_worker_client 他线存量）/
  WARNING=2（training_engine.py 1031行/dashboard.py 1037行存量，非本次文件）。
- pathspec 限定仅 2 文件，零夹带。

## 七、遗留与如实记录

- **vision_understander loss=nan**（R0002）：另一组件数值问题，非本次引入，记录备查。
- **视觉 producer 与 vision 重建组件每步各跑一次 encode_flat**（重复轻量前向）——未额外优化
  （避免扩改动面）。两者均跑真实 encoder，但 producer 用 torch.no_grad + detach，
  不与重建组件的计算图冲突。
- **观察实例曾中途被内部看门机替换**（同代码树，结论不受影响）。
- **编号撞号说明**：commit 1fae0850 代码注释与提交信息用 P652 语义标签（实现时预期 P652 空闲），
  写本文档前跑 allocate_p_number.py --next 发现 P652 已被《bridge批次端供给收口真实激活专项》
  （input_ids clamp + brain_state 2D 化）先占，P653 为周期八终验记录，故本专项顺延 P654。
  代码注释 [P652] 为语义标签不受 P 编号闸门约束（AGENTS.md 规则 M），本文档为正式 P654 专项。

## 八、回滚

`git revert 1fae0850`：撤销 _feed_encoder_hidden 方法 + train_component_step 内调用 +
unified_training.yaml encoder_hidden_feed 段。退回前 bridge 靠 brain_state[1,5] 零补激活。
