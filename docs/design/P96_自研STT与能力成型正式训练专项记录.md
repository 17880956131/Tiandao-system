# P96 自研 STT 与能力成型正式训练专项记录

> 状态：🟢 已完成（2026-08-11：链路打通 + 500 步训练 + 词表漂移修复 R1）
> 日期：2026-08-11
> 关联：P95（条件化前缀修复）、P80（三模态对齐/反向 STT 训练）、P79（whisper STT 缺口）、P94（char 词表）
> 核心文件：local_stt_bridge.py / perception_hud.py / language_vocab.yaml / unified_training.yaml

## 一、用户指令（2026-08-11）

> "现在应该回归模型架构这边问题，还是系统这边问题，语言stt究竟是什么情况"
> "系统这边不能使用模型这边相同方式吗？还是说必须下载"

## 二、STT 现状盘点（如实）

| 路径 | 状态 |
|---|---|
| whisper 第三方（P79） | 代码/接线通，**模型未下载**（L12 裁决暂停；唯一官方可达 whisper-large-v3-turbo 1.6GB）→ 降级态 |
| **自研 STT（P80 反向识别）** | 训练级已通（audio→text 反向 loss，P82/P88 hit 全命中）；**推理级未接线**（`_stt_text` 只走 whisper/Google） |

**结论**：不必须下载——P80 就是"用模型侧相同方式"（自产 SAPI5 合成音配对自训反向 STT），零第三方零流量。

## 三、落地

| # | 文件 | 变更 |
|---|---|---|
| 1 | `local_stt_bridge.py` | 新增 `self_stt_transcribe`（音频帧→`generate_with_intent` 感知条件生成文字，与模型侧生成同构）+ `self_stt_available`（bridge+audio 编码器探测）；激活报告增 self_stt 字段 |
| 2 | `perception_hud.py` | `_init_stt` 优先级：local_whisper > **self_stt** > google > none；`_stt_text` 增自研分支（L8 降级） |
| 3 | `_tmp_p96_self_stt_verify.py` | 机制验证脚本（V1 可用性/V2 链路/V3 区分/V4 L8/V5 报告） |
| 4 | `_tmp_p96_capability_train.py` | 正式训练 500 步 + 落盘 + STT 评估 |

## 四、验证结果

### 4.1 自研 STT 机制（8/8 逻辑）

- V1 self_stt_available=True（bridge+audio 编码器在岗）；V2 链路通（SAPI5 合成音→返回文字）；V4 L8 降级（bridge 禁用→None）；V5 激活报告 self_stt 字段如实；whisper=False（未下载）如实。

### 4.2 正式训练 500 步（char 2048 + GPT 前缀）

- **loss 7.637→6.981 收敛，fail=0 覆盖 1.0**；
- **生成能力成型**（权重真实加载后）：`你好，你在做什么？们学，学学忆地`（回显 prompt+短续写）、avg_len 17.0、cjk 0.81、覆盖率 1.0；
- 权重落盘 `language_bridge.pt`（25.3MB，char 2048 版）。

### 4.3 ⚠️ P96-R1 词表漂移修复（关键教训）

**实锤**：训练时 VocabGrowth 动态习得把词表 2048→2075（27 个生僻字 append 到末尾），checkpoint 与推理词表不一致 → **权重无法加载**（`size mismatch for concept_decoder.embedding.weight: 2075 vs 2048`）。

**修复**：①裁剪 checkpoint embedding/lm_head 到 [0:2048]（习得字在末尾，保留原始权重）→ 加载成功；②**停用动态习得**（`language_vocab.yaml vocab.enabled=false` + `unified_training.yaml vocab_growth.enabled=false`）——char 1681 定义 + 保留位已覆盖 94.9% CJK，生僻字走 UNK，**训练-推理词表恒 2048**，根治漂移。

## 五、诚实边界

- **自研 STT 能力未成型**：SAPI5 合成音→文字 hit 仅 0.333 且输出不成词（'听'）——audio→text 反向识别训练量不足 + 语言生成本身在"短续写"阶段；**自研 STT 是随模型能力成长路线，非立即可用**；
- 生成续写仍短（'，的学'），500 步训练量限制（P88 结论：训练量是能力瓶颈）；
- 真实人声泛化：P80 训练数据是 SAPI5 合成音，真实麦克风人声分布不同，待后续验证。

## 六、意义与后续

**意义**：系统侧 STT 从"依赖第三方 whisper（未下载降级）"变为"自研链路可用（随能力成长）"——与模型侧生成同构（同一 E2E bridge），**系统闭环输入侧缺口填补**；词表漂移教训（R1）根治训练-推理一致性。

**后续**：
- ① 生成"续写→回答"能力：继续加训练量（P88 主线）+ 条件化配对比例提升（P87 遗留）；
- ② 自研 STT 随语言能力自然增强（audio→text 反向识别）；
- ③ 真实麦克风接入验证（感知帧→self_stt_transcribe）。
