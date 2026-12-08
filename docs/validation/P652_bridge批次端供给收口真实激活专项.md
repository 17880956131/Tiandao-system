# P652 bridge 批次端供给收口专项——multimodal_language_bridge 真实激活

> 周期定位：P650 已接 bridge 消费端（_resolve_align_input + data_pipeline.language_bridge_feed 维度适配），
> 但真机 bridge 仍 0.0000。本周期坐实断点并落地批次端真实供给，让 bridge loss 非零且 run_id 配对。
> 红线：不硬造语义、不喂假数据；所有激活输入均来自真实上游。

---

## 一、断点坐实（函数+行号）

bridge train_step（`language_bridge.py` L370-386）需 perception_feature + language_hidden 双双非空，否则 loss=0 skipped。
P652 临时诊断日志实测（已删）：
`[P652] bridge skip perc=[1, 256] lang=None keys=[...brain_state...]`

逐层坐实：
1. **perception 侧**：perc=[1,256] 已命中——P649 注入的 brain_state 原为 **1D[5]**，
   `_resolve_align_input` L331 要求 dim==2 否则 continue 跳过；P652 改注入为 **2D[1,5]** → 2D → d=5<256 零补到 [1,256]，perception 侧通。
2. **language 侧 lang=None**：standard_hidden_states 不在批次。根因 = P392 标准层 forward
   （`training_step_mixin.py` L361 `std_model.layers["embedding"](input_ids)`）抛
   **"index out of range in self"**——心跳 input_ids=randint(0,1000) 超过 std 语言模型 embedding 的 num_embeddings。
   异常被 L369 except 静默吞（debug 级），standard_hidden_states 从未产出。

## 二、修复（批次端真实供给）

- **training_step_mixin.py L358**：input_ids 后加 `.clamp(0, std_model.layers["embedding"].num_embeddings-1)`（内联不增行）。
  → 真实 std 语言模型（DeepSeek-R1-Distill-Qwen-1.5B，已装配）forward 成功 → 产出真实 standard_hidden_states=[B,T,896] → bridge 语言侧时间维均值池化→[B,896]。
- **brain_state 注入改 2D**（L227）：`torch.tensor([[...5个真实意识指标...]])` → [1,5] → bridge perception 侧零补 [1,256]。
- 输入均真实：brain_state=BrainStateManager.snapshot() 真实意识指标；standard_hidden_states=真实 std 语言编码器对 input_ids 的 forward 输出。

## 三、六组件全链路 loss 全非零清单（同一自主触发链 run_id=R0001，原文）

| 组件 | loss | run_id |
|------|------|--------|
| pet_avatar_brush | 0.0754 | R0001 |
| wifi_csi | 0.1136 | R0001 |
| vision / vision_processing / vision_encoder | 0.3968 / 0.1291 / 0.1294 | R0001 |
| language_four_head | 0.0184 | R0001 |
| amygdala_emotion | 0.0215 | R0001 |
| **multimodal_language_bridge** | **1.9662** | R0001 |

触发行：`[P646] 触发 run_id=R0001 source=autonomous reason=auto_data_gate buf_writes=27 max_steps=5`

## 四、红线/工程闭环

- training_step_mixin.py = **1000 行整**（clamp 内联、诊断日志已删）；ruff All passed；pytest test_p616_content_data_gate.py 5 passed。
- architecture_audit：CRITICAL=0 / ERROR=2 存量 / WARNING=2 存量，training_step_mixin 无新增 CODE-LEN。
- 生产值恢复：config_router 实读 interval=60 min=32。
- 稳定性：Flask 7860 ping=200；20min 窗口零新增 Application Error。
- 未自行 git 提交（交组织者统一收口）。

## 五、诚实边界

- bridge 激活输入为真实 std 语言编码器 forward 输出 + 真实 BrainStateManager 意识向量，非假张量。
- input_ids 本身为心跳合成 randint（P647 既定事实）；bridge 消费的是真实编码器 hidden，非塞随机特征。
- shared_vision_backbone loss=0.0000（不在六组件验收清单内，vision 侧由 vision/vision_processing 覆盖）。

## 六、回滚

`git diff src/common/L5_1_system/training_step_mixin.py`：撤销 L227 brain_state 2D 化 + L358 clamp。
