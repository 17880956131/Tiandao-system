# P534 循环深度（RLT）三步链专项：执行与验证记录

> 状态：已交付 | 日期：2026-09-14 | 主线关联：P287（矩阵持久化）→ P288（自主回路）→ P289（循环深度）
> 触发来源：抖音 RLT（循环线性 Transformer）视频分析 → 用户下令"执行1根据结果修正执行2再根据结果修正3"

---

## 一、起因与目标

### 1.1 视频参考（RLT 技术路线）

用户提供抖音 RLT 视频链接（正文不可提取，仅获取标题标签：#transformer神经网络架构 #循环循环变换器 #RLT）。基于 RLT 公开认知：

- **循环深度**：同一层权重在时间步上循环应用，有效深度 = 循环步数 K，**参数/显存不随深度增长**（vs 传统堆层：深度 = 层数，显存 ∝ 层数）
- **线性注意力**：KV 缓存 → 固定状态向量，上下文显存 **O(1)**（推理为状态机递推，训练可并行展开）
- **循环步数 K 为运行时可变量** → 可接入自适应机制

### 1.2 项目痛点映射

| 项目痛点 | RLT 解法 |
|---|---|
| 硬件不够只能 **1 层四头**（层数瓶颈反复出现） | 1 层权重循环 K 次 = 有效 K 层，参数不变 |
| 上下文/显存不足 | KV → 固定状态向量 O(1) |
| 训练/推理必须统一计算图 | RLT 训练（展开并行）与推理（状态递推）同一权重同一图 |
| 自适应维度层数扩展机制 | 循环步数 K 为运行时变量，天然接入自适应 |

### 1.3 三步执行链

用户指令：**执行1 → 根据结果修正执行2 → 再根据结果修正3**

- ① 循环深度（同权重循环增加有效深度）
- ② 状态化上下文（KV 压缩为固定状态向量，O(1) 显存）
- ③ 自适应循环步数（K 接入自适应机制）

---

## 二、执行 ① 循环深度（已完成 + AB 验证）

### 2.1 实现

文件：`src/common/L4_1_models/integrations/freq_prob_concept_decoder.py`（CRLF 行尾，改动用 Python io 脚本保留原行尾）

- `__init__` 新增 `loop_depth: int = 1`（默认 1 = 传统单层，完全兼容旧路径）
- `forward` 四头块改造：同一四头注意力块权重循环 `loop_depth` 次（隐藏态传递 + 每轮状态门控），尾部 logits 融合不变
- 冒烟：参数量 1127.3 万**不变**，`depth=4` 与 `depth=1` 输出不同（循环生效），`depth=4` 与默认路径一致

### 2.2 AB 验证（tmp/recurrent_depth_ab.py）

口径：同语料（中文 500 行，60 批 ×4×128）、seed 42、300 步、AdamW lr=5e-4、clip 1.0、状态条件全零；生成前缀"人工"，max_len 16。

| 指标 | depth=1 | depth=4 | 结论 |
|---|---|---|---|
| loss（首→末） | 4.820 → 0.151 | 0.685 → **0.020** | 表达力显著提升（同参数、loss 降 7.5 倍） |
| 训练耗时 | 81s | 211s | 计算量 ∝K（预期内） |
| 生成 | `?人<UNK>人人分<UNK>高百看看…` | `?人<UNK>人人人人人人…` | **depth=4 重复崩溃（过拟合）** |

### 2.3 结论（执行 1 结果 → 修正执行 2 的依据）

- ✅ 循环深度**有效**：同参数获得更大有效深度，loss 显著更低
- ⚠️ 直接循环 K 次在小语料（31KB）上**过拟合 → 生成重复崩溃**（loss 0.02 过低 = 记忆固化）
- 修正方向：需要**信息瓶颈/正则**对抗重复 → 执行 2 采用状态化上下文（固定状态向量 = 信息瓶颈）

---

## 三、执行 ② 状态化上下文（验证失败，记录为负面结论）

### 3.1 实现（前缀均值版）

- `__init__` 新增 `state_context: bool = False`；开启时创建 `ctx_proj`（Linear d_model→d_model，+26.2 万参数）+ `ctx_gate`（可学习门控，初始 0.1）
- `forward`：位置 t 的历史状态 = **前 t 个 token 均值**（`cumsum - x`，排除自身防泄露），经 `ctx_proj` 注入
  - 训练：cumsum 并行（快）
  - 生成：O(1) 递推维护 running_mean，只喂新 token + 状态
- 冒烟通过（前向/生成/参数量 1153.5 万）

### 3.2 AB 验证（tmp/state_context_ab.py）

口径：depth=4，200 步，同语料同 seed。

| 指标 | depth=4（无状态化） | depth=4 + state_context |
|---|---|---|
| loss（首→末） | 5.715 → **0.164** | 7.472 → 0.253（更差） |
| 最长重复游程 | 4 | 17（更差） |
| 重复占比 | 30.4% | **87.0%（崩溃）** |
| 生成 | `…了了了了金了百了十山升…` | `?人<UNK>…的<UNK>×N（全 UNK）` |

### 3.3 失败根因（重要负面结论）

1. **信息瓶颈过强**：前缀均值丢失顺序/位置信息，模型学不到"当前 token 后该接什么"，被迫输出高频 token（UNK 崩溃）
2. **训练/推理不一致**：训练时每个位置 attend 全序列，生成时只喂单 token + 均值状态 → 分布偏移
3. **结论：保留四头 softmax 注意力，不替换线性注意力**（回答"未决问题"：I 头/频率-概率机制保留）

---

## 四、执行 ③ 自适应循环步数（已完成 + AB 验证）

### 4.1 实现（基于 ①② 结果的修正方案）

- `__init__` 新增 `adaptive_loop: bool = False`、`max_rep_run: int = 4`
- `generate` 循环内**运行时重复游程检测**：连续重复 token 超阈值 → 自动将循环深度降至 1（保留四头 softmax 注意力）
- 签名支持逐次覆盖：`generate(..., adaptive_loop=None, max_rep_run=None)`

### 4.2 AB 验证（tmp/adaptive_loop_ab.py）

口径：训练 depth=4（200 步，loss 0.232，权重保存 `tmp/depth4_200steps.pt`）→ **同权重** 3 seed（11/22/33）对比裸生成 vs 自适应生成。

| 指标（3 seed 均值） | 裸生成 | 自适应生成 |
|---|---|---|
| 最长重复游程 | 10.7 | **5.0** |
| 重复占比 | 68.1% | **21.7%** |
| 生成示例 | `?人<UNK>…<UNK>×N` | `?人<UNK>在<UNK>和<UNK>…正确??出个??帽子各天学` |

### 4.3 结论

- ✅ 自适应循环步数**有效**：检测到重复自动降 K → 重复占比 68.1% → 21.7%，生成出现有意义词形
- 最终推荐配置：**loop_depth=4（训练表达力）+ adaptive_loop=true（运行时防重复）**

---

## 五、配置接入（configs/unified_training.yaml）

```yaml
# [P289] 循环深度（RLT）三步链
p289:
  loop_depth: 4            # 循环深度（有效深度×K，参数不变）
  state_context: false     # 状态化上下文（验证失败，默认关闭）
  adaptive_loop: true      # 自适应循环步数（推荐开启）
  max_rep_run: 4           # 重复游程阈值（超阈值自动降 K）
```

---

## 六、架构合规

- ✅ 未创建独立模块/训练器/验证脚本/补丁脚本（改动全部在核心解码器内；tmp/ 脚本为一次性验证，符合 P145）
- ✅ 单文件 ≤1000 行（解码器 456 行）、行 ≤100 字符
- ✅ 架构审查：freq_prob_concept_decoder 无新增 WARNING
- ✅ CRLF 行尾保留（Python io 脚本编辑）
- ⚠️ 未 git 提交（沿用会话基线约定）

---

## 七、产物清单

| 产物 | 路径 |
|---|---|
| 解码器改造（loop_depth/state_context/adaptive_loop） | `src/common/L4_1_models/integrations/freq_prob_concept_decoder.py` |
| 配置接入 | `configs/unified_training.yaml`（p289 段） |
| ① 改造脚本 | `tmp/p289_loop_depth_edit.py` |
| ① AB 脚本 + 结果 | `tmp/recurrent_depth_ab.py` + `tmp/recurrent_ab.json` |
| ② 改造脚本 | `tmp/p289_state_context_edit.py` |
| ② AB 脚本 + 结果 | `tmp/state_context_ab.py` + `tmp/state_context_ab.json` |
| ③ 改造脚本 | `tmp/p289_adaptive_loop_edit.py` |
| ③ AB 脚本 + 结果 | `tmp/adaptive_loop_ab.py` + `tmp/adaptive_loop_ab.json` |
| depth=4 训练权重（可复现） | `tmp/depth4_200steps.pt` |

---

## 八、遗留与未来方向

1. ~~**循环深度训练正则**：dropout/噪声注入/权重衰减，进一步降低过拟合~~ → **已验证（见第九节①）**：弱正则（dropout=0.05 + weight_decay=0.001 + 无噪声）有效，重复占比 68.1%→55.1%；强正则（0.1/0.01/噪声）过强反而退化（72.5%）
2. **状态化上下文的改进版**（若未来要做）：需保留顺序信息的状态（可学习加权池化/门控状态），且训练必须 chunked 递推保证训练推理一致——当前均值版结论为**不可行**，不要复用它
3. ~~**K 的自适应上限**：接入 architecture_limits.yaml / 自适应维层机制~~ → **已完成（见第九节②）**：`max_loop_depth: 8` 写入配置，解码器实例化时 clamp 验证通过（99→8）
4. **迁移风险提示**：`freq_prob_concept_decoder.py` 为 CRLF 行尾，任何后续编辑必须用 Python io 脚本保留原行尾（Edit 工具会 OLD_STRING_NOT_FOUND）

---

## 九、后续项验证（① 训练期正则 + ② K 上限接入）

> 执行日期：2026-09-14 | 用户指令："依次执行验证"

### 9.1 ① 训练期正则（AB 两轮：强正则失败 → 弱正则成功）

**实现**：解码器 forward 循环块之间加 `self.drop = nn.Dropout(dropout)`（eval 自动关闭）；训练时配合 AdamW weight_decay + 状态条件噪声。

**第一轮（强正则，失败）**：dropout=0.1 + weight_decay=0.01 + 噪声 std=0.01

| 指标 | 无正则 | 强正则 | 结论 |
|---|---|---|---|
| avg 最长重复游程 | 10.7 | **14.7** | 更差 |
| avg 重复占比 | 68.1% | **72.5%** | 更差 |
| 生成特征 | 纯 UNK 重复 | 出现罕见词（speed/metalloid）后迅速 UNK 退化 | 三重正则叠加过强 |

根因：dropout 0.1 在循环 4 次中累积（有效信号衰减严重）+ weight_decay 0.01 对 11M 小模型过强 + 噪声——三重叠加导致模型学不到稳定模式，退化到高频 token。

**第二轮（弱正则，成功）**：dropout=0.05 + weight_decay=0.001 + 无噪声

| 指标 | 无正则 | 弱正则 | 结论 |
|---|---|---|---|
| avg 最长重复游程 | 10.7 | **10.0** | 略降 |
| avg 重复占比 | 68.1% | **55.1%** | **降 13 个百分点** |
| 生成特征 | `?人<UNK>在<UNK><UNK>和<UNK>…` | `?人<UNK>效益speed娱乐?…`、`?人<UNK>?法国<UNK>…` | **出现有意义中文词（效益/法国/娱乐），词形多样性提升** |

**结论**：弱正则是当前小模型（11M）小语料（31KB）的甜点配置。推荐：`dropout=0.05, weight_decay=0.001, 无噪声`。

产物：`tmp/regularization_ab.py` + `tmp/regularization_ab.json`（强正则）、`tmp/regularization_weak_ab.py` + `tmp/regularization_weak_ab.json`（弱正则）、`tmp/depth4_reg_200steps.pt`、`tmp/depth4_reg_weak_200steps.pt`。

### 9.2 ② K 上限接入 architecture_limits（已完成 + 验证通过）

**实现**：
- `configs/architecture_limits.yaml` 新增 `max_loop_depth: 8`（循环深度上限，防过拟合+内存兜底）
- `src/common/L1_0_definitions/config/architecture_limits.py`：`_DEFAULTS` 新增 `max_loop_depth: 4`（L8 安全缺省），文档注释更新
- 解码器 `__init__`：延迟导入 `get_limits()`，实例化时 `self.loop_depth = min(loop_depth, max_loop_depth)`（L8 异常时不 clamp，不 crash）

**验证**：

| 输入 loop_depth | 配置 max_loop_depth | 实例化后 | 结论 |
|---|---|---|---|
| 4 | 8 | 4 | 正常通过 |
| 99 | 8 | **8** | clamp 生效 |

**结论**：循环深度上限已接入统一架构上限配置体系，与 `max_layers/max_d_model/max_kv_len` 同级，配置驱动而非硬编码。

产物：`tmp/p289_loop_depth_limit_edit.py`（一次性改造脚本）。

### 9.3 后续项总结

| 后续项 | 状态 | 关键结论 |
|---|---|---|
| ① 训练期正则 | ✅ 验证完成 | 弱正则（dropout 0.05 + wd 0.001）有效，重复 68.1%→55.1%；强正则过强不可用 |
| ② K 上限接入 | ✅ 完成 | max_loop_depth=8 写入 architecture_limits，解码器 clamp 验证通过 |

**最终推荐配置（P289 全套）**：`loop_depth=4 + adaptive_loop=true + dropout=0.05 + weight_decay=0.001 + max_loop_depth=8（上限兜底）`
