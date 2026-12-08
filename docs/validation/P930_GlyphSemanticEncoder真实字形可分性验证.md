# P930 GlyphSemanticEncoder 真实字形特征可分性验证

> 作者：天道系统感知/训练线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-30
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 性质：P297 隔离探针实测；**registered 零启用**；不回退 P915 A/B/C/D、P916 规则 Y、P917、P918-P929、SIOF、P914、unified_latent 0.945、P489 enabled、P274/P661/P770 tokenizer 链、p927/p928/p929 registered。

## 编号确认

- `allocate_p_number.py --next` → **930**（P913/P914-P929 已用；实查 P930 计数=0）。
- 内存前置：avail≈10.88GB（>2GB，<20.43GB 红线）。

## 审计锚点修正（诚实）

P927 审计锚点称 GlyphSemanticEncoder 为"CNN字形+笔画LSTM+部首嵌入+拼音→128D"。**实测修正**：本类 `GlyphSemanticEncoder` 输出 `GlyphFeatures` 是 **7 维标量**（stroke_count/stroke_complexity/horizontal_ratio/vertical_ratio/symmetry/enclosure/pictographic_score），**非 128D 神经网络 embedding**。128D 神经版在 `PictographicNeuralEncoder`（sensor/pool/orchestrator.py:357），需 sensor pool 真实字形图像数据。

## 判据表（真实字符批次）

探针：共享"青"声旁类内 [清/晴/情] vs 异字 [山/水/好]。

| 判据 | 实测 | 判定 |
|---|---|---|
| ①类内 cos（同形旁） | 清/晴 0.9921、清/情 0.9886、晴/情 0.9964 → **mean 0.9923** | 高 |
| ②异字 cos | **mean 0.9685** | 高 |
| ③可区分度 delta | 0.9923 − 0.9685 = **0.0239** | ❌ **未达** |
| ④与 5D 波值对比 | 5D 波值跨字 0.9837；7D 字形 delta 仅 0.024，同样不可分 | 如实 |

**未达根因（诚实）**：7D 标量字形特征中 stroke_count（整数 3/5/7）与小浮点特征量级悬殊，余弦被尺度主导，处处 ~0.97-0.99；类内/异字几乎无区分（delta=0.024）。规则标量特征不具备字符语义可分性，与 5D 波值同病。

**下一候选登记（不冒充）**：真正可分的字符语义需 PictographicNeuralEncoder 128D 神经特征，但**条件不足**（需 sensor pool 真实字形图像数据），登记待数据就绪。

## 接线方案登记（未启用）

- 因可分性未达，**不登记生产接线启用**；保持 registered 零启用。
- 若未来 PictographicNeuralEncoder 128D 真实特征验证达标，接线方案=128D→WaveToUnifiedHead 上游替换 5D 波值输入，待拍板。

## 收口 / 遗留

- 文件：P930 文档 + 索引；探针 tmp/ 不提交。
- 遗留：①GlyphSemanticEncoder 7D 标量不可分（delta 0.024）；②PictographicNeuralEncoder 128D 神经特征待真实字形图像数据；③审计锚点 128D 描述已修正（属 PictographicNeuralEncoder 非 GlyphSemanticEncoder）。
- 不回退已生效机制。
