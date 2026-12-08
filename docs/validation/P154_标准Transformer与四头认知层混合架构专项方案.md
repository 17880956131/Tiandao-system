# P154 标准Transformer与四头认知层混合架构专项方案

> 创建时间：2026-08-31
> 状态：验证中
> 关联：P153 全脑训练机制验证、语言区域Transformer优化

---

## 一、背景与问题

### 1.1 发现的问题

在验证12层Transformer模型时，发现以下根本问题：

| 问题 | 严重程度 | 说明 |
|------|---------|------|
| SelfAssemblingModel架构不匹配 | 🔴 严重 | core_encoder是单层ModuleDict，无层索引，无法加载24层预训练权重 |
| 权重注入不完整 | 🔴 严重 | 72%权重被跳过，224个参数缺失，模型基本随机初始化 |
| 层数不足 | 🔴 严重 | 1层模型完全无法生成，6层只能输出前几个有意义token |
| GQA实现错误 | 🟡 中等 | 权重层面简单repeat，而非注意力计算时分组 |
| tokenizer.decode bug | 🟡 中等 | 嵌套列表未展平 |

### 1.2 两个方向

**方向A：标准Transformer**
- 优点：能正常加载预训练权重，生成质量有保证
- 缺点：不是四头Transformer，不符合项目设计

**方向B：四头Transformer（SelfAssemblingModel）**
- 优点：符合项目设计，有intent/reflection/cognitive/protocol四头
- 缺点：无法加载预训练权重，需从头训练，生成乱码

### 1.3 结合思路

将两个方向结合：**标准Transformer负责基础语言能力 + 四头认知层负责高级认知功能**

---

## 二、混合架构设计

### 2.1 整体架构

```
输入token
    ↓
Embedding层（加载预训练权重）
    ↓
标准Transformer骨干（24层，加载预训练权重）
    ├── 注意力：14头Q + 2头KV（GQA）
    ├── FFN：896 → 4864 → 896（SwiGLU）
    └── RMSNorm
    ↓
认知适配器（Cognitive Adapter）
    ├── Down Projection：896 → 256（降维到认知空间）
    ├── 四头认知层（Four-Head Cognitive）
    │   ├── Intent Head：意图识别与目标导向
    │   ├── Reflection Head：自我反思与纠错
    │   ├── Cognitive Head：认知推理与决策
    │   └── Protocol Head：协议控制与行为规范
    └── Up Projection：256 → 896（升维回标准空间）
    ↓
Output Norm（加载预训练权重）
    ↓
LM Head（tie_embeddings，与embedding共享）
    ↓
输出token
```

### 2.2 标准Transformer骨干配置

| 参数 | 值 | 来源 |
|------|-----|------|
| vocab_size | 151936 | Qwen2.5预训练 |
| d_model | 896 | Qwen2.5预训练 |
| n_layers | 24 | Qwen2.5预训练 |
| n_heads | 14 | Qwen2.5预训练 |
| num_kv_heads | 2 | Qwen2.5预训练 |
| head_dim | 64 | d_model / n_heads |
| ffn_dim | 4864 | Qwen2.5预训练 |
| 注意力机制 | GQA | 14Q头分组共享2KV头 |
| FFN激活 | SwiGLU | gate_proj * ff1 |
| Norm | RMSNorm | Qwen2.5预训练 |

### 2.3 四头认知层设计

#### Intent Head（意图头）

```python
class IntentHead(nn.Module):
    """意图识别与目标导向"""
    def __init__(self, cognitive_dim=256):
        self.intent_mlp = nn.Sequential(
            nn.Linear(cognitive_dim, 128),
            nn.SiLU(),
            nn.Linear(128, cognitive_dim)
        )
        self.intent_gate = nn.Sigmoid()  # 意图强度门控
    
    def forward(self, x, goal=None):
        intent = self.intent_mlp(x)
        if goal is not None:
            intent = intent + goal  # 外部目标注入
        gate = self.intent_gate(intent.mean(dim=-1, keepdim=True))
        return intent * gate
```

#### Reflection Head（反思头）

```python
class ReflectionHead(nn.Module):
    """自我反思与纠错"""
    def __init__(self, cognitive_dim=256, history_len=10):
        self.history_encoder = nn.GRU(cognitive_dim, cognitive_dim, batch_first=True)
        self.reflection_mlp = nn.Sequential(
            nn.Linear(cognitive_dim * 2, 128),  # 当前 + 历史
            nn.SiLU(),
            nn.Linear(128, cognitive_dim)
        )
        self.error_detector = nn.Linear(cognitive_dim, 1)  # 错误检测
    
    def forward(self, x, history=None):
        if history is not None:
            _, hidden = self.history_encoder(history)
            combined = torch.cat([x, hidden.squeeze(0)], dim=-1)
        else:
            combined = torch.cat([x, torch.zeros_like(x)], dim=-1)
        reflection = self.reflection_mlp(combined)
        error_score = torch.sigmoid(self.error_detector(reflection))
        return reflection * (1 - error_score)  # 抑制错误输出
```

#### Cognitive Head（认知头）

```python
class CognitiveHead(nn.Module):
    """认知推理与决策"""
    def __init__(self, cognitive_dim=256, n_steps=3):
        self.reasoning_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=cognitive_dim, nhead=4, 
                dim_feedforward=512, batch_first=True
            ) for _ in range(n_steps)
        ])
        self.decision_proj = nn.Linear(cognitive_dim, cognitive_dim)
    
    def forward(self, x, intent=None, reflection=None):
        # 多步推理
        for layer in self.reasoning_layers:
            x = layer(x)
        # 融合意图和反思
        if intent is not None:
            x = x + intent
        if reflection is not None:
            x = x + reflection
        return self.decision_proj(x)
```

#### Protocol Head（协议头）

```python
class ProtocolHead(nn.Module):
    """协议控制与行为规范"""
    def __init__(self, cognitive_dim=256, n_protocols=8):
        self.protocol_embeddings = nn.Embedding(n_protocols, cognitive_dim)
        self.protocol_selector = nn.Linear(cognitive_dim, n_protocols)
        self.control_mlp = nn.Sequential(
            nn.Linear(cognitive_dim * 2, 128),
            nn.SiLU(),
            nn.Linear(128, cognitive_dim)
        )
    
    def forward(self, x, protocol_id=None):
        if protocol_id is None:
            protocol_id = self.protocol_selector(x).argmax(dim=-1)
        protocol = self.protocol_embeddings(protocol_id)
        combined = torch.cat([x, protocol], dim=-1)
        return self.control_mlp(combined)
```

### 2.4 认知适配器

```python
class CognitiveAdapter(nn.Module):
    """连接标准Transformer和四头认知层"""
    def __init__(self, d_model=896, cognitive_dim=256):
        self.down_proj = nn.Linear(d_model, cognitive_dim)
        self.intent_head = IntentHead(cognitive_dim)
        self.reflection_head = ReflectionHead(cognitive_dim)
        self.cognitive_head = CognitiveHead(cognitive_dim)
        self.protocol_head = ProtocolHead(cognitive_dim)
        self.up_proj = nn.Linear(cognitive_dim, d_model)
        self.norm = nn.RMSNorm(d_model)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x, history=None, goal=None, protocol_id=None):
        # 降维到认知空间
        cognitive = self.down_proj(x)
        
        # 四头并行处理
        intent = self.intent_head(cognitive, goal)
        reflection = self.reflection_head(cognitive, history)
        cognitive_out = self.cognitive_head(cognitive, intent, reflection)
        protocol = self.protocol_head(cognitive_out, protocol_id)
        
        # 融合四头输出
        fused = cognitive_out + intent + reflection + protocol
        
        # 升维回标准空间，残差连接
        x = x + self.dropout(self.up_proj(fused))
        return self.norm(x)
```

---

## 三、训练策略

### 3.1 三阶段训练

#### 阶段1：冻结标准层，训练认知层

```python
# 冻结预训练权重
for param in standard_transformer.parameters():
    param.requires_grad = False

# 只训练认知适配器
optimizer = AdamW(cognitive_adapter.parameters(), lr=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=10000)
```

**训练目标**：
- 多模态对齐：图片→语义→文字
- 反思纠错：错误输出→反思→修正
- 意图决策：情境→意图→行动

#### 阶段2：微调最后6层标准层

```python
# 解冻最后6层
for param in standard_transformer.layers[-6:].parameters():
    param.requires_grad = True

optimizer = AdamW([
    {'params': standard_transformer.layers[-6:].parameters(), 'lr': 1e-5},
    {'params': cognitive_adapter.parameters(), 'lr': 1e-4},
])
```

#### 阶段3：全模型微调

```python
# 全部解冻
for param in model.parameters():
    param.requires_grad = True

optimizer = AdamW(model.parameters(), lr=5e-6)
```

### 3.2 损失函数

```python
def hybrid_loss(logits, labels, cognitive_outputs, targets):
    # 标准语言模型损失
    lm_loss = cross_entropy(logits, labels)
    
    # 认知辅助损失
    intent_loss = mse(cognitive_outputs['intent'], targets['intent'])
    reflection_loss = mse(cognitive_outputs['reflection'], targets['reflection'])
    protocol_loss = cross_entropy(cognitive_outputs['protocol'], targets['protocol'])
    
    # 总损失
    total = lm_loss + 0.1 * intent_loss + 0.1 * reflection_loss + 0.05 * protocol_loss
    return total
```

---

## 四、与全脑模型的对接

### 4.1 定位：全脑模型的语言区域

```
全脑模型
├── 感觉区域（视觉、听觉、触觉）
├── 运动区域（语音合成、动作控制）
├── 记忆区域（短期记忆、长期记忆）
├── 语言区域 ← 混合架构部署于此
│   ├── 标准Transformer骨干（语言皮层）
│   └── 四头认知层（前额叶）
└── 执行区域（决策、规划）
```

### 4.2 多模态输入接口

```python
def forward_with_multimodal(self, input_ids, visual_features=None, 
                            audio_features=None, history=None):
    # 文本嵌入
    x = self.embedding(input_ids)
    
    # 注入多模态特征
    if visual_features is not None:
        x = x + self.visual_proj(visual_features)
    if audio_features is not None:
        x = x + self.audio_proj(audio_features)
    
    # 标准Transformer处理
    x = self.standard_transformer(x)
    
    # 四头认知处理（带历史状态）
    x = self.cognitive_adapter(x, history=history)
    
    # 输出
    logits = self.lm_head(self.output_norm(x))
    return logits
```

---

## 五、验证计划

### 5.1 验证步骤

1. **标准Transformer骨干验证**
   - 构建24层标准Transformer
   - 加载全部预训练权重
   - 验证4个测试文本的生成质量
   - 预期：能正常生成有意义的文本

2. **四头认知层单元测试**
   - 分别测试四个头的前向传播
   - 验证输出形状和数值范围
   - 测试历史状态管理

3. **认知适配器集成测试**
   - 连接标准层和认知层
   - 验证端到端前向传播
   - 测试梯度回传

4. **混合架构生成验证**
   - 随机初始化认知层
   - 验证生成是否正常（认知层初始为恒等映射）
   - 对比有无认知层的生成差异

5. **训练验证**
   - 小样本训练认知层
   - 验证损失下降
   - 验证生成质量提升

### 5.2 验收标准

| 指标 | 标准 |
|------|------|
| 标准Transformer生成 | 4个测试文本均能生成有意义内容 |
| 认知层前向传播 | 输出形状正确，无NaN/Inf |
| 端到端运行 | 无报错，内存占用合理 |
| 梯度回传 | 所有可训练参数有梯度 |
| 训练收敛 | 100步内损失下降 |

---

## 六、关键决策点

### 6.1 认知维度选择

| 维度 | 优点 | 缺点 | 推荐 |
|------|------|------|------|
| 128 | 训练快，内存小 | 表达能力有限 | ❌ |
| 256 | 平衡表达能力和训练成本 | - | ✅ 推荐 |
| 512 | 表达能力强 | 训练慢，内存大 | ⚠️ 可选 |

### 6.2 四头交互方式

| 方式 | 说明 | 推荐 |
|------|------|------|
| 并行 + 求和 | 四头独立计算，输出求和 | ✅ 简单有效 |
| 串行 | 意图→反思→认知→协议 | ⚠️ 计算量大 |
| 交叉注意力 | 四头之间交叉注意力 | ❌ 过于复杂 |

### 6.3 适配器位置

| 位置 | 说明 | 推荐 |
|------|------|------|
| 最后一层之后 | 只在输出前加认知层 | ✅ 简单 |
| 每6层插入一个 | 多层认知处理 | ⚠️ 可选 |
| 每层都插入 | 深度认知融合 | ❌ 计算量太大 |

---

## 七、风险与应对

| 风险 | 影响 | 应对措施 |
|------|------|---------|
| 认知层干扰语言生成 | 生成质量下降 | 初始化为恒等映射，渐进式训练 |
| 训练不收敛 | 认知层无法学习 | 降低学习率，增加warmup |
| 内存不足 | 24层+认知层OOM | 梯度检查点，混合精度 |
| 四头功能冗余 | 部分头无实际作用 | 消融实验，必要时简化 |

---

## 八、实施进度

- [x] 问题诊断与分析
- [x] 混合架构设计
- [x] 专项文档构建
- [ ] 标准Transformer骨干实现与验证
- [ ] 四头认知层实现
- [ ] 认知适配器实现
- [ ] 端到端集成测试
- [ ] 训练验证
- [ ] 对接全脑模型

---

## 九、关联文档

- P153 全脑训练机制验证专项方案
- P145 独立模块与训练孤岛根治方案
- docs/design/NEW_MODULE_COMPONENT_GUIDELINES.md
- src/common/L4_0_engines/modeling/self/assembling/model.py
