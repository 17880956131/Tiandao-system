# P92 生成 PAD 屏蔽修复专项记录（标点/单字级输出根因）

> 状态：🟢 已完成（2026-08-11 验证 5/5 通过）
> 日期：2026-08-11
> 关联：P91（续训实证生成停在标点/单字级，指向生成侧）、concept_decoder.py / concept_decoder_tf.py（概念流解码器）

## 一、用户指令（2026-08-11）

> "继续"

P91 结论修正：训练量加量 loss 收敛但生成 avg_len 未提升——瓶颈在**生成侧**。执行生成侧诊断（P92），定位标点/单字级输出的直接根因。

## 二、诊断（实锤）

| 证据 | 事实 |
|---|---|
| 每步 top-5 logits | **PAD(0) logit=9.889，远超真实词 ~7.3、EOS ~5.5** |
| 原始 token_ids | `[5, 0, 5373, 3837, 0, 0, ...]`——**大量 PAD(0)** 夹零星真实 token |
| 解码过滤 | `_decode_tokens_to_text` 过滤 (0,5,6) → 只剩零星标点/单字（"，"/"的"） |
| 配置 | `concept_decoder.type: transformer` → **Transformer 版解码器**（LSTM 版同病） |

**根因**：训练 CE 用 `ignore_index=0` 忽略 PAD 位置，模型学到的分布中 PAD logits 最高；但**推理采样时 PAD(0) 未被屏蔽**且概率最高 → 生成大量 PAD → 解码过滤后只剩标点/单字。这是 **P91 标点级输出的直接根因**（与训练量无关的机制缺陷）。

## 三、方案

### 3.1 修复

`ConceptStreamDecoder.generate`（LSTM 版）与 `ConceptStreamDecoderTransformer.generate`（Transformer 版，生产配置）**推理时屏蔽 PAD(0)/SOS(5)**——生成池只允许真实词 + EOS（start_token 已作起点）：

```python
# 生成池屏蔽 PAD/SOS（训练 ignore_index=0 忽略 PAD；推理不屏蔽 → PAD 污染）
for _ban in (0, 5):
    if 0 <= _ban < logits_step.size(-1):
        logits_step[0, _ban] = float("-inf")
```

### 3.2 落地清单

| # | 文件 | 变更 |
|---|---|---|
| 1 | `src/common/L4_1_models/matrix/concept_decoder.py` | LSTM 版 generate 屏蔽 PAD/SOS |
| 2 | `src/common/L4_1_models/matrix/concept_decoder_tf.py` | Transformer 版 generate 屏蔽 PAD/SOS（生产路径） |
| 3 | `scripts/verified/_tmp_p92_gen_diag.py` | 生成侧诊断（top5 logits / 原始 token_ids / 解码策略敏感性） |
| 4 | `scripts/verified/_tmp_p92_pad_mask_test.py` | 验证脚本 |
| 5 | `docs/design/P92_生成PAD屏蔽修复专项记录.md` + 联动索引 | 本记录 |

## 四、硬约束

- **训练路径零影响**：compute_e2e_loss 不经 generate（验证回归 loss=8.828 正常）；
- **L8**：屏蔽为 in-place logits 操作，任何词表尺寸安全；
- **EOS 保留**：正常终止（不在 max_len 卡死）。

## 五、验证结果（2026-08-11，5/5 通过）

`scripts/verified/_tmp_p92_pad_mask_test.py` → `data/training_cache/p92_pad_mask_report.json`

| # | 检查项 | 结果 | 关键数据 |
|---|---|---|---|
| V1 | 生成无 PAD/SOS 污染 | ✅ | 4/4 样本序列主体无 0/5 |
| V2 | 生成有实质内容 | ✅ | avg_len **11.8**（修复前 ~3.0 标点级），含汉字样本 3/4 |
| V3 | 跨输入有区分 | ✅ | 4/4 distinct（非固定复读） |
| V4 | 正常终止 | ✅ | n_tokens 6-18（修复前卡 33=max_len） |
| V5 | 训练路径回归 | ✅ | compute_e2e_loss=8.828 正常 |

**前后对比**：
```
修复前：token_ids=[5,0,5373,3837,0,0,...] → 文本 "，的"/"，"（标点/单字）
修复后：token_ids=[5,3837,...]（无 PAD） → 文本 "斯:，。的在，王"（真实词元参与）
```

## 六、验收与后续

- ✅ P92 根因修复：**PAD 污染消除**（机制缺陷，与训练量无关，无需重训）——生成从标点/单字级恢复为真实词元序列；
- ✅ 两版解码器（LSTM/Transformer）同步修复，训练路径零影响；
- **后续（诚实边界）**：生成文本仍非流畅中文（BPE 15 万词表下训练量不足 + 生成策略待优化）——修复消除的是"机制级退化"，质量提升仍需：
  - ① 生成策略（温度/top-k/长度控制）按 P92 诊断数据调优；
  - ② 训练量/数据侧继续演进（P88/P91 已证量变到瓶颈，需质变）；
  - ③ 服务对话（P89）将自动受益于本次修复（generate_with_intent 输出质量提升 → 沉淀经验质量提升）。
