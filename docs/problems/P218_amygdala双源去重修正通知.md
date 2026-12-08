# P218 amygdala 双源注册去重修正通知（给 P706 线）

> 状态：待执行 · 侧别：治理线 · 类型：跨线修正通知
> 作者：豆包 Doubao 主控 · 生成方式：AI 辅助 · 生成模型：豆包（版本不可见）
> 复核：P707 已独立复核 · 生成日期：2026-10-14 · 工具来源：豆包工作区

## 一、决定（请 P706 线执行）

**删除 `configs/services/training/trainable/trainable_components.yaml:72` 的 `amygdala_emotion` 冗余声明**（或其 `enabled` 置 false + 注释"P707/P218：冗余待删"）——以 `configs/services/training/unified/brain_trainable_components.yaml:474` 的 `amygdala_emotion_module`（完整实现）为**唯一真源**。

## 二、依据（实际文件实证）

| 项 | brain 侧（唯一真源，`brain_trainable_components.yaml:474`） | tc 侧（冗余，`trainable_components.yaml:72`） |
|---|---|---|
| id | `amygdala_emotion_module` | `amygdala_emotion`（**id 不一致**） |
| 实现指向 | ✓ `class_path: common.L4_1_models.emotion.amygdala` + `class_name: AmygdalaEmotionModule` | ✗ 无 file/class |
| 参数 | ✓ kwargs 完整（emotion_dim 64 / td_alpha 0.1 / td_gamma 0.9） | ✗ 仅 config_section: amygdala_train |
| 装载能力 | ✓ 可被引擎直接装载 | ✗ 空壳声明（无实现指向） |

**风险**：两处均 `enabled: true`——若都被装载，amygdala 将**注册两次**，训练循环中 train_step 被调两次（重复计算/重复梯度/统计污染）。tc 侧声明无实现指向，删除不影响任何装载。

## 三、边界与执行路径

- 本通知**不代改**在途文件（规则 S：多执行线提交责任，他线文件他线改）；
- 该文件当前为**你线 P706 在途（工作区 M 状态）**——请在**你线提交时一并删除该声明**（同一文件同一批次，无跨文件冲突）；
- 删除后本项收尾闭环；如保留占位请置 `enabled: false` + 上述注释，勿留双源 enabled=true 状态。

## 四、附（同文件相关，P217 已发）

同文件的 `multimodal_perception enabled: true`（目标退化，裁推理通路不挂梯度）与 `multimodal_language_bridge → E2ELanguageBridge`（实现指向待对齐 MultimodalLanguageBridge）修正见 P217，可一并处理。
