# 语言域双 LM 只读核实登记（运行时铁证：标准层内嵌 self.layers，无重复挂载）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-29
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 关联：P910 全量装配（84b11b8）、P226 标准层接入、P392 蒸馏/P518 等参数扩散链
> 性质：**只读零改动**（规则 V 不下线任何组件）；架构决策留用户。

## 一、运行时铁证（活实例 introspection，非猜测）

`language_four_head`（load_config 生产装配，118,952,537 参数）：

| 属性 | 运行时实测 |
|---|---|
| `layers`（标准层 ModuleList） | **present，89,474,304 参数** ← P226 StandardTransformerBlock 栈 |
| `standard_model` 属性 | **absent（不存在独立 attribute）** |
| `_attn_layers` / `_ffns` / `_ffn_norms` | **absent（活实例上无）** |
| loop_controller | present，504,001 |
| cognitive_layer（FourHeadCognitiveLayer） | present，364,804 |
| intent_head（IntentHead） | present，299,401 |
| awareness_matrix（CognitiveAwarenessMatrix） | present，1,285,769 |
| embedding / lm_head | 各 26,096,000（vocab 29125 compact） |
| MRO | FourHeadLanguageModel → ForwardMixin/GenerateMixin/VwnMixin/Module/TrainMixin |
| d_model/n_layers/n_heads/vocab | 896 / 6 / 14 / **29125（vocab_compact 32k）** |

**关键澄清（修正上轮）**：P907 警告里的 `_attn_layers.0..23`/`_ffns.0..23` 是**被加载的 checkpoint** 的折叠布局键，不是活模型结构。活模型用 `self.layers`（89.5M 标准层）。该警告=checkpoint 折叠命名与活模型 `layers.*` 命名错配（load 失败不阻断准入），**不是活模型有两套标准层**。

## 二、118.9M 来源判定 + standard_model 核实

- 118.9M 是**完整的 FourHeadLanguageModel**，标准层就是内嵌的 `self.layers`（89.5M StandardTransformerBlock 栈，four_head_model.py:498-499 `self.layers=ModuleList([StandardTransformerBlock(...)])`）。
- **无独立 `standard_model` 属性**——P226 的"标准层"并非外挂 attribute，而是 FourHeadLanguageModel 内部的 `self.layers`，承载第三方 Qwen 权重（vocab_compact 32k 折叠）。

## 三、运行时同源性结论：无同权重两份挂载

- **生产 load_config 只装配一个 `language_four_head`**（一个 FourHeadLanguageModel，标准层 self.layers 内嵌）。
- 不存在"标准块被单独再挂一份入优化器"——生产里 self.layers 就是唯一标准层，入统一优化器一次。
- "双 LM"是我在全量装配探针里手动 new 第二个 FourHeadLanguageModel（vocab 151936，227.7M）注入 `_trainable_components` 造成的**探针 artifacts**，不是生产双挂载。

## 四、判定结论：b（设计本体）——标准层内嵌承载第三方权重，非重复挂载

- **设计意图吻合**：标准层（self.layers 89.5M）= 第三方权重容器（P226 接入 + P392 蒸馏 + P518/P554/P678/P702/P818/P408 参数扩散链），外层挂四头层（cognitive_layer 轻量 MoE + intent_head + awareness_matrix）。这是用户澄清的"标准层=第三方权重容器、四头层=意图"组合体。
- **无 a（重复挂载）**：生产无同权重两份入优化器。
- **无需最小去重**：生产本就单实例；探针补挂的第二实例在探针结束即弃，不进生产装配。
- **P48R3 印证**：四头优势仅限小数据稳健性，训练量放大后传统 Transformer 可自学隐式意图——标准层（传统 Transformer 栈 self.layers）承载第三方权重是设计本体，不构成冗余。

## 五、维度/层数循环 + 压缩折叠在语言域落点登记（任务 3）

| 落点 | 现状实查 |
|---|---|
| 压缩折叠 vocab_compact | 已生效：vocab_size=29125 ← `data/datasets/text/vocab/vocab_compact_32k`；embedding+lm_head 各 26M（全量 151936 会 ~135M） |
| 标准层（第三方权重容器） | 已生效：`self.layers` 6 个 StandardTransformerBlock，89.5M，承载 Qwen 第三方权重 |
| 四头层组合 | 已生效：cognitive_layer(轻量 MoE) + intent_head + awareness_matrix 外挂在标准层之外 |
| 维度/层数循环 loop | loop_controller present（504k）+ loop_norm，num_loops 折叠机制在位 |
| SelfAssemblingModel 折叠布局 | checkpoint 侧用 `_attn_layers`/`_ffns` 折叠键；活模型侧用 `self.layers`——二者命名映射待对齐（P907 警告，不阻断） |
| SIOF grow_* 对语言区 | 本次只读未触发 grow；语言区当前 d_model=896/6 层 compact 折叠版（非旧备注 512/1层 9.3M） |

## 七、P907 checkpoint 折叠命名 ↔ 活模型命名映射登记（不阻断，登记为准）

| checkpoint 键（折叠布局） | 活模型属性 | 说明 |
|---|---|---|
| `_attn_layers.{i}.{attn/q/k/v/o}` | `layers.{i}.self_attn.*` | checkpoint 把每层注意力折叠到 `_attn_layers` 数组；活模型用 `self.layers`（StandardTransformerBlock 栈，89.5M） |
| `_ffns.{i}.{up/down/gate}` | `layers.{i}.mlp.*` | checkpoint 折叠 FFN 到 `_ffns` 数组 |
| `_ffn_norms.{i}` | `layers.{i}.input_layernorm/post_attn_layernorm` | 折叠 norm |

- **不阻断原因**：该警告发生在"尝试加载一个折叠布局 checkpoint 到活模型"时——活模型 `load_state_dict(strict=True)` 报 missing `layers.*` / unexpected `_attn_layers.*`。活模型自身结构完整（self.layers 89.5M），不依赖该 checkpoint 才能跑；P907 警告是**加载路径的键名错配**，不是模型缺层。
- **对齐候选（登记，不改代码）**：
  1. 加载侧做键名重映射（`_attn_layers.{i}.* → layers.{i}.self_attn.*`），在 load_state_dict 前用 state_dict key rename——最小侵入；
  2. checkpoint 落盘侧统一写 `layers.*` 命名（与活模型一致），消除折叠别名；
  3. 长期：checkpoint 折叠布局仅用于存储压缩，加载器内置布局适配器。
- **当前状态**：活模型用 self.layers 正常实例化（affe7382 铁证）；第三方权重（Qwen）经 P226/P392 链走 standard 容器加载，不经过该折叠 checkpoint；P907 警告不阻断训练准入。

## 八、诚实保留

- 本结论经活实例 introspection 修正了上轮 0a80dff"双 LM 并存"表述：生产为单 FourHeadLanguageModel，标准层内嵌 self.layers；探针第二实例是 artifacts。
- checkpoint 折叠布局命名（_attn_layers）与活模型（layers）映射需后续对齐，本线不强行修复。
- 零生产代码改动（只读）；规则 V 不下线任何组件；未回退已生效机制。
