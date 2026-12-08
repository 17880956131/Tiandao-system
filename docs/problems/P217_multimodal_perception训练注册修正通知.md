# P217 multimodal_perception 训练注册修正通知（给 P706 线）

> 状态：已拍板待执行 · 侧别：治理线 · 类型：跨线修正通知
> 作者：豆包 Doubao 主控 · 生成方式：AI 辅助 · 生成模型：豆包（版本不可见）
> 复核：P707 已独立复核 · 生成日期：2026-10-14 · 工具来源：豆包工作区

## 一、拍板决定（用户已确认）

**multimodal_perception 裁为推理通路，不挂梯度——请 P706 线移除/禁用其在 trainable_components.yaml 的训练注册**（或等"重写训练目标"专门开发立项后再注册）。

## 二、依据（P707 三证裁决，源码实证）

| 证 | 证据 | 结论 |
|---|---|---|
| ① 训练接口 | duck-type，未正式继承可训练基类 | 不齐 |
| ② loss 目标 | **退化**：`multimodal_engine.py:331` `fused.pow(2).mean()` **无 target**——梯度只把融合层压向零；`:318-319` `None→torch.zeros` 是 loss 恒定的代码成因 | 缺 |
| ③ 消费点 | 仅自注册，无 registry ID、无外部消费 | 缺 |

**关键结论**：即使修好数据门（P705 批次对齐），该组件接真数据后**梯度方向仍错**——不是"数据没喂到"，是"训练目标本身无意义"。注册进训练现场只会让引擎调一个学错方向的 loss。

## 三、请 P706 线执行的动作

1. **移除或禁用** `trainable_components.yaml` 中 `multimodal_perception enabled: true` 注册条目（工作区在途 +14 行中的该条）；
2. 如需保留占位，标注 `enabled: false` + 注释"P707：目标退化待修，推理通路，暂不挂梯度"；
3. **附（同批冲突）**：同文件注册的 `multimodal_language_bridge → E2ELanguageBridge` 与 P707 裁决的实现指向不符——裁决的应训练实现是 **MultimodalLanguageBridge**（language_bridge.py:28，train_step@342 跨模态余弦对齐 + P652 专喂）。请对齐或裁决保留哪一实现。

## 四、边界与留待

- 本通知**不代改** P706 在途文件（规则 S：多执行线提交责任，他线文件他线改）；
- 若 P706 已提交，请在下一轮提交中修正；
- amygdala 双源去重（tc.yaml:72 redundant）与目标退化专项开发维持 P707 §7 原计划，不受本通知影响。
