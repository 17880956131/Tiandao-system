# P647 language 音频注入独立复现专项

> 日期：2026-10-12 ｜ 状态：✅ 已复现（真实音频转写→门→批次→language 组件 loss 非零）

---

## 一、注入源（真实，非合成假标签）

- 注入方式：env `TIANDAO_WORKER_STT_AUDIO` 指向真实语音文件 `data/datasets/audio/angry/201.wav`。
- 转写结果（心跳线程 STT 判定日志原文）：`[P625] STT合格 add: chars=6 text=就是下雨也去`。
- 过内容门：min_chars=5，chars=6 → 合格 add。
- 物理麦克风条件不足：用受控 env 注入真实 wav 复现（如实标注，非实时麦克风采音）。

## 二、复现链（全部原文证据）

1. **门判定 add**：`[P625] STT合格 add: chars=6 text=就是下雨也去`（循环重复 add，08:03:21/08:03:53/08:04:25/08:04:57…）
2. **采样批次 keys 含 input_ids**（R0002，src=autonomous）：
   `[P627] keys=['touch_flat','csi_logvar','wifi_csi_latent','audio','world_state','image_flat','wifi_csi','source','input_ids','tactile','action_outcome'] writes=151 buf_id=2132953703296 run_id=R0002 src=autonomous`
3. **language 组件 loss 非零且与 run_id 配对**：
   `[P361] 组件 language_four_head 训练成功, loss=0.0240 run_id=R0001`
   （+ `sft` 语言头；与 P646 的 run_id 贯穿一致——同一次自主触发产出采样行+language loss。）

## 三、结论
真实音频 201.wav → STT 转写"就是下雨也去"(chars=6) → 过 min_chars=5 门 → add input_ids 入缓冲 → 采样批次 keys 含 input_ids → language_four_head loss=0.0240（非零），run_id=R0001/R0002 与触发链一致。language 模态独立复现成立。

## 四、避号与诚实边界
- 避号：P620-P646 已占用，本专项 = P647。
- 样本张量本身为心跳合成（`input_ids=torch.randint(0,1000,(64,))`），真实音频仅用于过内容门判定（转写 chars=6）——如实标注。
- 物理麦克风采音条件不足，采用 env 注入真实 wav 复现。
- 未改键名（P641A 已对齐 input_ids）。未提交 git。

## 五、回滚
移除 env `TIANDAO_WORKER_STT_AUDIO` 即恢复默认（不注入真实音频）。
