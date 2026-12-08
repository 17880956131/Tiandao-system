# P94 词表收敛回归 char 专项记录

> 状态：🟢 已完成（2026-08-11 验证 60/200 步通过；最终根因移交 P95）
> 日期：2026-08-11
> 关联：P93（词表-训练量失配结论）、P40（BPE 大词表转正）、P95（条件化根因实锤）
> 核心文件：language_vocab.yaml / unified_training.yaml / core.py

## 一、用户指令（2026-08-11）

> "继续"

执行 P93 主线方向①：词表收敛（15 万 BPE → 字符级 2048）。

## 二、背景（P93 结论）

45 组合策略搜索：BPE 151665 词表 × 千级训练量严重失配（欠拟合），最优汉字率仅 0.417 且复现不稳定。词表收敛回归 char 2048（unified_vocab_freq.json 1681 字符，CJK 94.9%）：千级训练量即可学字分布（每字类数百次暴露），与当前训练量匹配。

## 三、落地

| # | 文件 | 变更 |
|---|---|---|
| 1 | `configs/model/language_vocab.yaml` | mode: qwen_bpe→char；enabled: false→true（恢复字符级习得）；qwen_bpe 资产保留（tokenizer.json / knowledge_extracted_decoder.pt 零损失） |
| 2 | `configs/services/training/unified/unified_training.yaml` | vocab_growth.seq_len: 64→32（char 1 字=1 token） |
| 3 | `src/common/L4_1_models/matrix/core.py` | `_init_concept_decoder_knowledge` 配置驱动选知识底座：char→char_2048_knowledge.pt（2026-08-05 BPE→char 子词行平均聚合产物 (2048,128)）；qwen_bpe→knowledge_extracted_decoder.pt (151665,128)；L8 兜底 |
| 4 | `scripts/verified/_tmp_p94_char_vocab_verify.py` | 验证脚本（机制 + 短训 + 对比） |
| 5 | `data/training_cache/_p94_bpe_backup/` | BPE 训练产物 language_bridge.pt 备份（172MB） |

## 四、验证结果（2026-08-11）

### 60 步（机制 + 方向验证，8/8 通过）

- V1 机制 6/6：vocab=2048、BPE 关闭、字符级 tokenize/解码、知识注入 maxdiff=0、往返还原；
- 训练后 **cjk=0.854**（vs BPE 最优 0.417，翻倍）；**复现稳定 span=0.073**（BPE 最优组合复现不稳定变标点串）；
- 生成样本从"乱码+符号"变为"纯中文字符组合"；
- ⚠️ avg_len=33 全满（60 步未学会 EOS 停止）。

### 200 步（EOS 学会，8/8 通过）

- loss 7.38→7.20 收敛（fail=1/200 覆盖 0.995）；
- **avg_len 33→8.33（EOS 学会自动停止）**；cjk=0.778；repeat=0.037；
- 生成样本 `你见你高好好` / `你到好你`——纯中文短句但**与 prompt 无关**；
- 对比 P88 BPE 300 步 avg_len 0.75（标点级）——char 200 步提升一个量级。

## 五、结论与移交

**词表收敛方向实证成立**（汉字率质变 + EOS 学会 + 复现稳定），但 200 步后生成仍与 prompt 无关、不成句——**提示词表不是全部根因**。移交 P95 做条件化架构诊断（P94 收尾诊断实锤：prompt 池化单向量 + 生成起点漂移，条件化弱才是主因）。

**核心价值**：char 词表（2048 输出类）成为后续所有训练的新基线——训练量-词表匹配 + 生成稳定 + 纯中文输出。
