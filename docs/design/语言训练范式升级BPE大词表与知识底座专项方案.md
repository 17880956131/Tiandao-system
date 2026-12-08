# 语言训练范式升级：BPE 大词表 + 知识底座专项方案（Phase 10-补丁40）

> **文档版本**：v1.0.0（2026-08-07）
> **状态**：✅ 已完成（机制验证，正式重训预引）
> **衔接**：[中文语料扩充专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/中文语料扩充专项方案.md)（补丁32/33/34/35）→ [预训练词表对齐与知识提取管道专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/预训练词表对齐与知识提取管道专项方案.md)（补丁12）→ 语言质量 Phase 11 前置

## 立项声明

- **输入来源**：用户核心质疑"有没有可能是语言的这一块必须要参照大语言模型的成熟构建才能有效学习？目前语言皮层/语言中枢状态不合理，不然学习效果怎么这么差；第三方开源 LLM 项目极少数据+几小时就能出好效果"→ "根据建议执行检查、修复、优化" → AskUserQuestion 拍板 **BPE 大词表 + 知识底座**
- **主线相关度**：纵向（语言皮层/语言中枢质量 → 意识上传语言撬棍）；直接参与
- **横向/纵向**：横向=词表链路（language_vocab.yaml → vocab_config → 解码器容量 → 训练 tokenize → 生成解码路径）；纵向=语言训练范式对齐 LLM 成熟构建
- **转正路径**：诊断实证 → 方案拍板 → 资产探索 → 实施 → 机制验证 → 文档登记

---

## 一、用户质疑与诊断实证（2026-08-07）

用户提出语言学习效果差的根本性质疑："8ep×600 训练后 LQ8 覆盖率=0、生成乱码，而第三方开源 LLM 项目极少数据+几小时就有好效果"。诊断实证（`_tmp_diag_language.py` / `_tmp_diag_loaded_gen.py`）：

| # | 实证 | 数据 |
|---|---|---|
| 1 | **词表覆盖率 0.186**（firefly 64 万句在 1681 char 词表下 81% 真实用字缺失） | 补丁32 实锤 |
| 2 | **训练大量输入是 UNK**：模型 81% 时间在预测/记忆 UNK → loss 收敛是假象（记忆化/预测 UNK） | 词表覆盖实证 |
| 3 | **LQ8 覆盖率=0 叠加生成退化**：评估输入=语料前 8 句模板（"你好/早上好"）+ 加载训练产物后真实生成乱码（"赴遍循核兴淘还惕娘…"） | 诊断脚本实证 |
| 4 | **VocabGrowth 0 习得**：`observe` 统计为 0（训练输入走不到正确路径），词表已覆盖高频字 | Hook 统计实证 |

**根因结论**：语言训练范式停留在"字符级小词表 + 静态模板语料"，与 LLM 成熟构建（**字节级 BPE 无 OOV + 完整句子 + 标准 next-token + 预训练知识底座**）在词表范式层面不对齐——这正是"学习效果这么差"的范式级原因。

## 二、历史前提与数据倒挂解除（如实记录）

- **2026-08-05 历史回退**：曾试 qwen_bpe 151665 因"词表-数据倒挂"（151665 输出类 vs 12.5 万字符训练语料，每类暴露 <1 次数学上不收敛）切回 char 2048，`language_vocab.yaml` 注明"qwen_bpe 保留为知识底座预引"。
- **2026-08-06 前提解除**：补丁32 引入 firefly 64 万句真实中文语料（原语料 63 倍）→ **数据倒挂前提解除**（151665 输出类 vs 64 万句 ≈ 每类有充分暴露机会）。
- **补丁40 转正**：用户拍板 BPE 大词表转正——"参照大语言模型成熟构建"正是 BPE 无 OOV 范式；第三方开源项目"极少数据几小时出效果"即此范式的验证（字节级 BPE 天然覆盖全部 UTF-8，无 OOV 待习得）。

## 三、方案设计：BPE 大词表（151665）+ 知识底座

| 构件 | 设计 | 文件 |
|---|---|---|
| **训练 tokenize 切 BPE** | `VocabGrowthHook.tokenize` 字符级 → 委托 `QwenBPE.encode`（[SOS=5]+ids+[EOS=6]，PAD=0 补齐，无 OOV） | [vocab_growth_hook.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/training/whole_brain/vocab_growth_hook.py) |
| **解码器容量 151665** | `language_vocab.yaml mode: qwen_bpe` → `get_vocab_capacity()` 返回 QwenBPE 实际大小 | [language_vocab.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/language_vocab.yaml) / [vocab_config.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/config/vocab_config.py) |
| **知识底座注入** | `core._init_concept_decoder_knowledge`：加载 `knowledge_extracted_decoder.pt` embedding.weight (151665,128) → 解码器 embedding + lm_head（tied 初始化近似）；**单位归一化消除模长偏差**（Qwen embedding 行模长编码源语料词频，不归一化则生成被高频英文子词主导——200 步实证纯 ASCII 垃圾） | [core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) |
| **生成解码路径 BPE** | `core._decode_tokens_to_text` 支持 `QwenBPE.decode`（跳过 SOS/EOS/PAD 标记 0/5/6）；懒加载缓存避免每次重解析大 JSON | [core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) |
| **序列/生成加长** | `unified_training.yaml vocab_growth.seq_len` 32→64（BPE 子词≈0.5 字/词）；`generate_with_intent`/`generate_concept_stream`/评估 max_len 32→64 | [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) / [e2e_language_bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/e2e_language_bridge.py) |
| **QwenBPE 缓存回环修复** | `save_cache` 引用不存在的 `self.merges` → 缓存永远写不进、每次启动重解析 7MB JSON；补 `self._merges` 存储 + `merges` property | [qwen_bpe.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/language/tokenizer/qwen_bpe.py) |
| **字符级习得停用（按设计）** | BPE 词表完整覆盖全 UTF-8 字节（无"词表外字符"）→ `language_vocab.yaml vocab.enabled: false`（VocabGrowth 报告"词汇习得关闭"，L8 降级可见） | [language_vocab.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/language_vocab.yaml) |

## 四、改动清单

| 文件 | 改动 |
|---|---|
| [qwen_bpe.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/language/tokenizer/qwen_bpe.py) | 补 `self._merges` + `merges` property（缓存回环修复） |
| [language_vocab.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/language_vocab.yaml) | `mode: char→qwen_bpe`；`enabled: true→false`（BPE 模式停用字符级习得）；前提说明更新 |
| [vocab_growth_hook.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/training/whole_brain/vocab_growth_hook.py) | `_bpe/_bpe_mode` 字段；`_init` BPE 加载（L8 回退字符级）；`tokenize` 委托 BPE；新增 `_tokenize_bpe` |
| [core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) | 解码器构造后 `_init_concept_decoder_knowledge`（归一化注入 embedding+lm_head，L8 回退随机）；`_resolve_bpe_decoder` 懒加载；`_decode_tokens_to_text` BPE 分支；`generate_concept_stream` max_len 64 |
| [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) | `vocab_growth.seq_len` 32→64 |
| [e2e_language_bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/e2e_language_bridge.py) | `generate_with_intent` max_len 32→64 |
| [training_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/training/whole_brain/training_engine.py) | `evaluate` max_len 32→64 |
| [unified_phase_patch.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/training/whole_brain/unified_phase_patch.py) | `evaluate` max_len 32→64 |

## 五、验证

### 5.1 资产预检（`_tmp_asset_check_p40.py`）
| # | 验证项 | 结果 |
|---|---|---|
| 1 | QwenBPE 本地缓存构建成功，vocab_size=151665 | ✅ |
| 2 | encode/decode 往返还原（"你好，请问人工智能的未来发展方向是什么？"） | ✅ |
| 3 | 知识底座 shape (151665, 128) 匹配解码器 | ✅ |
| 4 | firefly 语料 641,949 句在源 | ✅ |

### 5.2 机制验证（`_tmp_verify_p40.py`，60 步冒烟 11/11）
| # | 验证项 | 结果 |
|---|---|---|
| 1 | BPE 模式激活（vocab=151665，无 UNK，SOS/EOS/PAD 结构，往返还原） | ✅ |
| 2 | 解码器词表=151665；embedding=知识底座（maxdiff=0）；lm_head tied 初始化 | ✅ |
| 3 | 生成解码路径 BPE（token→中文） | ✅ |
| 4 | 短训 loss 收敛 13.03→4.56；生成含中文 | ✅ |

### 5.3 训练验证（`_tmp_verify_p40_train.py`，200/600 步 firefly 语料）

**关键发现链**（如实）：
1. 首版 tied 初始化（原始知识向量）200 步：loss 8.23→3.72（降 54.8%）但生成纯 ASCII 垃圾（"\n//&);"）→ **根因实锤：Qwen embedding 行模长编码源语料词频，高频英文子词模长主导采样**（语料本身 100% 中文，CJK 占比 0.77-0.98 实证非语料问题）。
2. 修复：知识向量单位归一化注入（消除模长偏差只留语义方向）→ loss 起点 13.1→1.09（知识底座+归一化生效），生成含中文词（"高于/贡献力量/社会主义"）混排。

### 5.4 正式重训实证（600 步，对齐旧 char 模式每 epoch 规模）

| 指标 | 训练前 | 训练后 | 说明 |
|---|---|---|---|
| loss 曲线 | — | 3.22→1.05→6.30→1.05→2.50 **大幅震荡** | 相对 char 模式 8ep×600 稳定收敛（loss 0.0061），BPE 训练动态不稳定 |
| 条件生成 CJK 占比 | 0.10 | 0.10（无提升） | 中英混合：'民政局 Control影整理走yモノ ML附出' |
| LQ8 生成∩语料覆盖率 | — | 0.168 | 有覆盖但句子不通顺 |

**如实结论（关键）**：词表范式修复（BPE 无 OOV + 知识底座）是"学习能有效发生的前提"，但 **600 步实证生成质量无提升** → 剩余瓶颈不在词表范式，而在：
1. **解码器架构**：128 维单层 LSTM，条件=随机矩阵状态+随机四头，容量远低于 LLM transformer decoder 栈；
2. **训练量**：600 步（BPE token 密度）相对"几小时"训练量微不足道；
3. **loss 震荡**：BPE 64 序列真实 token（~30）与 pad（~34）混合，pad 位置 loss 稀释学习信号且无 mask——训练动态需治理。

这正是对用户"语言必须参照 LLM 成熟构建"质疑的**完整回答**：词表范式必须 LLM 化（已转正 ✅），但 LLM 的成熟构建还包括 **transformer decoder 架构 + 大规模训练**（诚实差距，预引）。

## 六、如实差距（诚实边界）

1. **生成质量仍受架构+训练量约束**：概念流解码器为 128 维单层 LSTM（条件=随机矩阵状态+随机四头），与 LLM 的 transformer decoder 栈不在一个量级；200/600 步相对"几小时"训练量仍微不足道。BPE+知识底座修复的是**词表范式**（学习能有效发生的前提），不是**表达质量**（需架构升级+训练量）。
2. **旧 char 训练产物不兼容**：language_bridge.pt（2048 词表）与 BPE 解码器（151665）形状不匹配，加载被 L8 跳过（日志如实告警），BPE 范式从知识底座全新训练。
3. **字符级词汇习得按设计停用**：BPE 词表完整覆盖 UTF-8 字节，无"词表外字符"，VocabGrowth 报告"关闭"（L8 可见，非缺陷）。
4. 生成 EOS（id 6）学习慢：控制字节 token 需足够训练后模型才学会主动终止句子。

## 七、意义

**语言训练范式从"字符级小词表 + 静态模板"升级为"字节级 BPE 大词表（151665）+ Qwen 知识底座"**——这是用户质疑的"参照大语言模型成熟构建"的词表范式落地：
- **无 OOV**：覆盖率 1.0（此前 0.186），训练不再有 81% 时间学习 UNK 的假象收敛；
- **知识底座**：解码器以 Qwen 预训练 embedding 语义方向初始化（归一化无词频偏差），模型从"有语义先验"出发学习；
- **训练/推理同源**：训练 tokenize（QwenBPE.encode）与生成解码（QwenBPE.decode）同一词表同一标记约定（补丁5/29 词表统一治理在 BPE 范式下的延续）；
- **缓存回环修复**：QwenBPE 缓存可写入 → 启动不再每次重解析 7MB JSON。

## 八、预引

1. **正式重训**：8ep×600 BPE 全量重训（`scripts/verified/_tmp_unified_train_loop.py --epochs 8 --steps 600`），验证 LQ8 覆盖率/CJK 占比提升；
2. **训练动态治理**：BPE 训练 loss 震荡根因专项——①**pad 位置 loss 掩码**（compute_e2e_loss 对 PAD=0 位置忽略，避免 pad 稀释真实 token 学习信号）②lr 调度/梯度裁剪校准 ③序列按实际长度截断（减少 pad 占比）；
3. **解码器架构升级评估**：概念流解码器 LSTM→transformer decoder 栈（LLM 成熟构建的另一支柱），前置=正式重训后质量评估结论；
4. 生成 EOS 学习/长度控制策略（max_len 截断 vs 学 EOS 终止）；
5. 知识底座蒸馏式注入（软标签，补丁12 预引）；
6. 语言质量达标后：幻觉率真实测试（补丁9/24-落点2 前置）、语义级记忆检索（补丁2 预引）、工具调用实测（补丁30）。
