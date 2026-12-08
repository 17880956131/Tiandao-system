# P414 Laya 决策引擎算法融入与权重通道验证

> 创建时间：2026-09-28
> 关联专项：P408（第三方语言模型权重加载）、P412（学习树机制）、P310（第三方权重对齐事故）
> 状态：🟢 方案 A 已落地（Laya encoder 冻结 + 投影 + DecisionBridge + tokenizer + 训练注册），端到端文本验证通过

---

## 一、事故背景

### 1.1 起因

用户打开 `services/third_party/laya-main`，要求分析 Laya 模型并融入全脑决策引擎。

### 1.2 走过的弯路（已回滚）

| 错误做法 | 问题 | 处理 |
|---------|------|------|
| 创建 `laya_tools.py` 直接 `from laya import Router` 调用第三方代码 | 用户明确反对："不能直接集成第三方项目，要参考算法原理在全脑模型里重新实现" | 已删除 |
| 在 `real_tools.py` 注册 `laya_decision`/`laya_route` 工具 | 同上，直接调用第三方 API | 已移除注册 |
| 误以为"768=768 就对齐了" | 数值相等只是巧合，两个语义空间不同，必须过投影层 | 已纠正 |

### 1.3 正确路线

参考 Laya 算法原理（Type Embedding + 非自回归 Scorer），在全脑 `DecisionEngine` 里重新实现，权重通过全脑现有的 `CrossArchitectureProjection` + `MultiLayerLoopMapper` 通道接入。

---

## 二、Laya 算法原理分析

### 2.1 模型定位

Laya = Multilingual, non-autoregressive System 1 decision engine
- 单次前向 ~33ms
- 支持 100+ 语言
- 用 RLCD（Reinforcement Learning against strictly proper Scoring Rules）训练
- 路由器根据语言/任务类型选择 checkpoint

### 2.2 架构

```
输入文本 → ModernBERT Encoder → type_emb(3种决策类型)
                                    ↓
                              Scorer（非自回归打分）
                                    ↓
                              act_head（动作输出）
```

### 2.3 三种决策类型

| 类型 | 说明 |
|------|------|
| choice | 多选题 |
| score | 打分 |
| noul | 布尔判断 |

---

## 三、权重下载

### 3.1 下载配置

- HF_HOME: `data/models/hf/`
- 镜像站: `https://hf-mirror.com`（直连 huggingface.co 超时）
- 禁用 Xet: `HF_HUB_DISABLE_XET=1`（Xet CAS 401 错误）

### 3.2 三个 checkpoint

| Checkpoint | 大小 | 参数量 | hidden | 说明 |
|------------|------|--------|--------|------|
| `convaiinnovations/laya-multilingual` | 647 MB | 321.9M | 768 | mmBERT-base，100+语言 |
| `convaiinnovations/laya` | 2259 MB | 421.3M | 1024 | ModernBERT-large，英文 |
| `convaiinnovations/laya-typed-decisions` | 807 MB | 421.3M | 1024 | 决策类型微调版 |

### 3.3 决策头结构（multilingual）

| 参数 | 形状 | 说明 |
|------|------|------|
| `type_emb.weight` | (3, 768) | 3种决策类型嵌入 |
| `scorer` | LayerNorm(768)→Linear(768,768)→Linear(768,1) | 非自回归打分 |
| `act_head` | Linear(772,256)→Linear(256,2) | 动作输出（2分类） |
| `head.layers.0/1` | 2层 Transformer(768, FFN=3072) | 决策推理层 |
| `encoder.*` | ModernBERT 22层 | 文本编码器 |

**关键发现**：`act_head.0` 输入维度 = hidden + 4（768+4），4 是额外任务条件向量。

---

## 四、全脑现有通道机制

### 4.1 不是全脑所有区域都有自适应机制

| 机制 | 文件 | 服务脑区 |
|------|------|---------|
| CrossArchitectureProjection | `L4_0_engines/language/` | 语言区 |
| MultiLayerLoopMapper | `L4_0_engines/language/` | 语言区（四头） |
| AdaptiveLoopTransformerMixin | `L4_0_engines/modeling/self/assembling/` | 主模型 SelfAssemblingModel |
| DimensionalEvolution | `L3_0_base/models_cognitive/` | 认知调度层（全局） |
| AdaptiveDimensionIntegration | `L4_0_engines/training/` | 训练引擎 |

视觉/听觉区目前维度固定（visual=512, audio=256），未接入自适应。

### 4.2 维度和层数是两个独立机制

- **维度（宽）**：DimensionalEvolution 管 d_model 阶梯增长/剪枝
- **层数（深）**：AdaptiveLoopTransformer 管同一组 block 循环 K 次，等效深度=n_layers×num_loops
- 两者在 SelfAssemblingModel 主类汇合

---

## 五、通道验证结果

### 5.1 验证脚本

`tmp/verify_laya_channel.py`

### 5.2 验证链路

```
Laya state_dict (170 tensors: 134 encoder + 36 decision head)
    │
    ├─ CrossArchitectureProjection: 768 → 896（全脑标准层维度）
    │   输入 (2,10,768) → 输出 (2,10,896) ✅
    │
    ├─ MultiLayerLoopMapper: source=22, target=6, loops=4
    │   24 个虚拟位置映射 ✅
    │   loop0: layer0-5 ← Laya layer 0-5
    │   loop1: layer0-5 ← Laya layer 6-11
    │   loop2: layer0-5 ← Laya layer 12-17
    │   loop3: layer0-5 ← Laya layer 18-19 + 回绕 0-1
    │
    ├─ 模拟全脑标准层前向
    │   block(896维) 输出 (2,10,896) ✅
    │
    ├─ 决策头投影
    │   type_emb (3,768) → (3,896) ✅
    │
    └─ 梯度流通检查
        loss=0.6927, x.grad 存在, proj.weight.grad 存在 ✅
```

### 5.3 验证结论

✅ Laya **决策头**权重可通过全脑现有通道接入：
1. 维度投影：CrossArchitectureProjection 处理 768→896
2. 层数循环：MultiLayerLoopMapper 处理 22层→6层×3循环（18 虚拟位置，见 5.4 修正）
3. 梯度可流通：投影层和全脑标准层都能回传梯度
4. 决策头参数形状核对通过

### 5.4 架构不匹配发现（2026-09-28 追加，P414 go/no-go 闸门）

在准备灌 encoder 之前，对照全脑标准层 `StandardTransformerBlock`（`four_head_model.py:62`），发现 **4 处结构性不匹配**，不是形状对齐能解决的：

| 维度 | 全脑 StandardTransformerBlock | Laya/ModernBERT encoder | 可否通过投影解决 |
|------|------------------------------|------------------------|-----------------|
| 归一化 | **RMSNorm** (eps=1e-6) | **LayerNorm** (eps=1e-5) | ❌ 数值分布不同，直接灌会让激活漂移 |
| 位置编码 | **RoPE**（对 Q/K 做旋转） | **RoPE**（`position_embedding_type="sans_pos"`，靠 RoPE 编码位置） | ✅ **匹配**（修正：之前误判为绝对位置嵌入） |
| FFN | **SwiGLU**（gate/up/down 三矩阵，silu(gate)*up） | **常规 MLP**（Wi/Wo 两矩阵，GELU，intermediate=1152） | ❌ 3 矩阵 vs 2 矩阵，参数量对不上 |
| QKV | 分离的 W_Q/W_K/W_V（Q/K 有 bias） | 融合的 Wqkv (2304,768) | ⚠️ 可拆，但 ModernBERT 用融合 Wqkv，全脑标准层用分离 QKV |
| 注意力方向 | mask 由上层传入（可因果可双向） | 混合 full/sliding（每 3 层一个 full），双向 MLM | ⚠️ 上层不传 causal mask 即可 |

**结论：Laya encoder 直接灌全脑 StandardTransformerBlock 仍是 NO-GO。**
之前"83.1% 参数可映射"只看了形状，没看算子结构。虽然 RoPE 匹配了，但 SwiGLU(3矩阵) vs GELU MLP(2矩阵) 和 RMSNorm vs LayerNorm 仍是算子级差异，投影层补不上。

**改走的路线（方案 A）：**
- 不把 Laya encoder 权重塞进全脑标准层
- Laya encoder 作为**外部特征提取器**保留在自己的推理图里（推理时加载，不参与全脑训练）
- 用 CrossArchitectureProjection 把 Laya encoder 输出的 last_hidden_state (B,T,768) 投影到全脑语言维 (B,T,896)
- 投影后的向量喂给全脑决策头（已灌入）和后续脑区
- 全脑只训练投影层 + 决策头，Laya encoder 冻结

**备选方案 B**（如果将来要让 encoder 参与训练）：
- 在 `L4_0_engines/language/` 下新建 `LayaBiEncoderBlock`（LayerNorm + MHA + 绝对位置 + 常规 GELU MLP），专门承接 Laya 权重
- 按 P371 组件变体规则登记为 `laya_encoder_block:multilingual`，status=active
- 不污染 StandardTransformerBlock

**同时修正：MultiLayerLoopMapper 回绕问题**
- 原 NUM_LOOPS=4 → 24 虚拟位置 > 22 源层，loop3 末尾 `virtual % 22` 回绕到 source 0-1
- Laya layer 0-1 被 loop0 和 loop3 复用两次，梯度方向矛盾
- 已改为 NUM_LOOPS=3 → 18 虚拟位置，顺序用 Laya 0-17 层（覆盖率 81.8%），layer 18-21 暂不用
- 见 `tmp/verify_laya_channel.py` 注释

### 5.5 方案 A 落地（2026-09-28）

**组件**：`src/common/L4_0_engines/training/learning_tree/laya_bridge.py`

| 类 | 职责 | 可训练? |
|----|------|--------|
| `LayaFrozenEncoder` | 包装 transformers ModernBertModel，加载 Laya encoder 权重，冻结 | ❌ 全冻结 |
| `LayaDecisionBridge` | TrainableComponent：frozen encoder + CrossArchitectureProjection(768→128) + DecisionEngine | ✅ 投影+决策头 |

**加载方式**：
1. `AutoConfig.from_pretrained(encoder/config.json)` 读 ModernBERT config
2. `AutoModel.from_config(config)` 建空骨架
3. 读 `model.safetensors`，把 `encoder.*` 键名去掉 `encoder.` 前缀后 `load_state_dict`
4. 0 missing / 0 unexpected（键名完全对齐）
5. 冻结所有参数，切 eval

**前向链路**：
```
input_ids (B,T)
  → LayaFrozenEncoder (frozen, no_grad) → last_hidden_state (B,T,768)
  → mean pooling (带 attention_mask 加权) → (B,768)
  → CrossArchitectureProjection(768→128) → state (B,128)
  → DecisionEngine(state, decision_type) → action_probs, state_value
```

**验证结果**（`tmp/verify_laya_bridge.py`）：
- encoder 306.9M 参数全冻结 ✅
- proj.weight.grad 存在（投影层可训练）✅
- decision.actor/critic 梯度流通 ✅
- encoder 所有参数 grad is None（无梯度泄漏）✅
- train_step loss=1.18（policy=0.79 + value=0.40）✅

**配置注册**：`configs/services/training/unified/learning_tree_components.yaml` 新增 `laya_decision_bridge` 段，encoder_path/state_dim/action_dim/hidden_dim 全配置化。

---

## 六、DecisionEngine 已完成升级

文件：`src/common/L4_0_engines/training/learning_tree/decision_engine.py`

| 新增 | 说明 |
|------|------|
| `decision_type_embedding` | 3种决策类型嵌入（choice/score/noul） |
| `option_encoder` | 选项编码器 |
| `state_proj` | state_dim→hidden_dim 投影（打分用） |
| `scorer` | 专用打分头（LayerNorm+Linear+GELU+Linear→1） |
| `score_options()` | 非自回归打分方法 |
| `forward(decision_type=...)` | 支持决策类型参数 |

### 6.1 Laya 决策头权重初始化结果（2026-09-28 执行）

脚本：`tmp/inject_laya_to_decision.py`

| 项 | 结果 |
|----|------|
| Laya 决策头参数提取 | 35 个张量（type_emb/scorer/act_head/head.layers） |
| type_emb (3,768) → decision_type_embedding (3,256) | ✅ CrossArchitectureProjection 投影后灌入 |
| 三种决策类型前向 | ✅ choice/score/noul 均输出 (2,6) 动作概率 |
| score_options 打分 | ✅ state(2,128)+options(2,5,128) → scores(2,5) |
| 修复 score_options bug | ✅ 原 state(128) 直接 expand 到 hidden(256) 维度不匹配，加了 state_proj + 专用 scorer |

### 6.2 act_head 的 4 维条件向量来源（已查明）

看 Laya 源码 `laya/common.py:180`：

```python
feats = torch.stack([top2[:,0], top2[:,0]-top2[:,1], ent, k/255.0], -1)
```

| 维 | 含义 |
|----|------|
| 1 | top1 概率（最高选项置信度） |
| 2 | top1−top2 差距（决策锐度） |
| 3 | 选项分布熵（归一化） |
| 4 | 选项数/255（归一化） |

**这不是外部任务条件，而是模型自己算出的"决策自信度"特征**——act_head 根据当前决策有多自信，决定是否需要进一步推理。全脑 DecisionEngine 可复用这 4 维特征做"是否需要深度思考"的门控。

### 6.3 Laya encoder 灌入可行性分析

脚本：`tmp/analyze_laya_encoder_mapping.py`

ModernBERT 每层 5 个参数：
| Laya 参数 | 形状 | 映射目标 |
|-----------|------|---------|
| `attn.Wqkv.weight` | (2304, 768) | 需拆成 q/k/v 三个矩阵 |
| `attn.Wo.weight` | (768, 768) | out_proj |
| `mlp.Wi.weight` | (2304, 768) | mlp 第一层 |
| `mlp.Wo.weight` | (768, 1152) | mlp 第二层 |
| `mlp_norm.weight` | (768,) | 后 MLP 归一化 |

| 类别 | 数量 | 说明 |
|------|------|------|
| 可直接映射 | 90 | out_proj/mlp/norm/embedding |
| 需拆分 Wqkv | 22 | 22 层的合并 QKV 要拆成 q/k/v |
| 可灌入参数量 | 255M / 307M (83.1%) | |

---

## 七、待办

| 项 | 状态 | 说明 |
|----|------|------|
| ~~决策头权重初始化 DecisionEngine~~ | ✅ 完成 | type_emb 已投影灌入 |
| ~~act_head 4 维条件来源~~ | ✅ 查明 | 是决策自信度特征（top1/差距/熵/选项数） |
| ~~encoder 灌入可行性分析~~ | ✅ 完成（已推翻） | 形状可映射 83.1%，但算子结构不兼容（SwiGLU/RMSNorm），NO-GO |
| ~~P0-2 loss bug 修复~~ | ✅ 完成 | `decision_engine.py` 三处 `torch.tensor(0.0, requires_grad=True)` 改为 `_zero_loss()` |
| ~~MultiLayerLoopMapper 回绕~~ | ✅ 完成 | NUM_LOOPS 4→3，避免 loop3 回绕到 source 0-1 |
| ~~方案 A 落地~~ | ✅ 完成 | `laya_bridge.py`：frozen encoder + 投影 + DecisionBridge，验证通过 |
| ~~接入 tokenizer~~ | ✅ 完成 | encode_text() 支持多语言文本，手动 pad（pad_id=eos=1） |
| ~~接入全脑训练循环~~ | ✅ 完成 | 已注册到 unified_training.yaml 的 learning_tree.decision.components |
| 决策自信度门控 | 待做 | 把 4 维特征接入 DecisionEngine 做深度思考门控（**后置信号**，别当前置门控） |
| ~~Laya RLCD 训练方法融入~~ | ✅ 完成 | 	rain_step 已加 Brier score 分支，配置 	raining_method: rlcd 切换；typed-decisions 变体默认启用 |
| ~~Laya 路由器机制~~ | ✅ 完成 | 三个 checkpoint 全下载（multilingual 768 / english 1024 / typed 1024），router.checkpoints 路由表已填 |
| ~~写 Wqkv 拆分+键名映射脚本~~ | ❌ 取消 | 方案 A 不需要灌 encoder；走方案 B 时再写 |

---

## 八、教训记录

1. **不能直接调用第三方代码**——用户要求参考算法原理在全脑模型里重新实现
2. **数值相等 ≠ 语义对齐**——768=768 只是巧合，必须过投影层
3. **全脑有自己的自适应机制**——维度演化和层数循环是独立文件、独立机制，不能假设外部维度直接接上
4. **国内下载 HF 模型**——必须用 hf-mirror.com + HF_HUB_DISABLE_XET=1
5. **形状可映射 ≠ 架构可对齐（P414 追加，最重要）**——"83.1% 参数形状能对上"是表象，真正决定能不能灌的是算子结构：RoPE vs 绝对位置、SwiGLU vs 常规 MLP、RMSNorm vs LayerNorm，这三样任何一个对不上，权重灌进去就是噪声。下次跨架构灌权重，**先对照 forward 算子清单，再看 state_dict 形状**。
6. **MultiLayerLoopMapper 的 `%` 回绕是隐式陷阱**——`source_idx = virtual_layer % source_num_layers` 在 source < virtual 时会静默回绕，不报错。设计映射时必须让 `target_num_layers × num_loops ≤ source_num_layers`，否则前几层会被复用两次，梯度方向矛盾。
7. **P0-2 红线不是建议**——`torch.tensor(0.0, requires_grad=True)` 当 loss 是叶子节点无 grad_fn，统一引擎 backward 会报警。零损失必须挂在参数图上（`p.sum()*0`）。
