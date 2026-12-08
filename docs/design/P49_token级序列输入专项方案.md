# token 级序列输入专项方案（P49）

> **文档版本**：v1.0.0
> **文档层级**：Phase 10-算法治理（P48 后续专项）
> **日期**：2026-08-07
> **状态**：✅ 已完成（P49-E1 语义编码可训对比 5/5 通过）
>
> **联动文档（Phase 10 ←本专项→ Phase 11 连续链）**：
> - [全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md)（注册入口）
> - **上周期**：[P48 序列意图协议专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/P48_序列意图协议专项方案.md)（A1→B→A2 链路，M5 输入侧限制遗留 → 本专项立项）
> - **关联设计**：[P43 四头意图协议](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/P43_four_head_intent_protocol.md)（四头 Q+K+V+I 概率中线注入 + 意图协议路径）
> - **Phase 11（下周期前瞻）**：意识上传（核心算法全部达到可审计状态后，意识态反向接通）

### 立项声明（P0-C 立项闸门）

- **输入来源**：P48-A2 M5 关键发现——真实训练路径 `bridge._text_to_semantic` 把整句压成单语义向量再 `repeat(1,4,1)` 复制为序列，四头输入无 token 级位置结构 → I 头无法从输入获得位置分辨来源（复制序列 pos_std=0.0004 vs token 级 0.0023）
- **主线相关度**：核心主线——意图→认知矩阵链路。token 级序列输入是"序列意图协议兑现因果保留"的最后一块拼图
- **转正路径**：验证脚本对比（默认不可训 → E1 可训）→ 登记

---

## 一、验证结论回顾（P48-A2 M5，2026-08-07）

**已有证据（[p48_a2_verify.json](../../data/training_cache/p48_a2_verify.json)）**：

| 发现 | 数值 | 结论 |
|---|---|---|
| 真实输入形态 | `sem.repeat(1,4,1)` 整句复制序列 | I 头无 token 级位置结构来源 |
| 复制序列 pos_std | 0.0004 | 位置分辨≈0 |
| token 级序列 pos_std | 0.0023（未训练基线） | 输入形态本身提供位置差异 |

**核心结论**：P48 的 V→I 直注 + position_mix 解决了"I 头内部如何利用位置"，但输入侧如果只有整句复制的相同向量，I 头仍无位置结构可分辨。**修复方向**：token embedding 序列直入四头（保留 token 级结构），且语义编码需可训以充分驱动位置分辨。

---

## 二、六要素（强制链）

### 2.1 本周期目标（要素①）

| 阶段 | 目标 | 出口条件 |
|---|---|---|
| P49 | token 级序列输入改造验证 | M1 pos_std >5× 基线 + M2 生成不坍缩 + M3 逐位注入回归 + M4 输入形态对照 |
| P49-E1（决策后） | 语义编码可训对比 | 若默认不可训不达标 → 开启 embedding 梯度回传重验 |

### 2.2 上一周期已完成内容（要素②）

| 成果 | 证据 | 对本专项的意义 |
|---|---|---|
| P48 A1→B→A2 链路 | P48 方案 + p48_a1/b/a2_verify.json | I 头内部位置分辨已解决（V→I 直注 + position_mix），本专项聚焦输入侧 |
| 序列协议 3D 注入通道 | concept_decoder_tf.py `intent_protocol` 3D | 逐位注入工程可行，无需再改 |
| bridge.compute_e2e_loss 任意序列支持 | e2e_language_bridge.py L1013 `sem_seq.reshape(batch,-1,d_model)` | token 级序列 `(1,n,d)` 直接入训练损失 |

### 2.3 任务分解与依赖（要素③）

| 任务 | 依赖 | 说明 |
|---|---|---|
| token 级序列生成 | — | `core.concept_decoder.embedding(vg.tokenize(text))` → `(1,n,d)` |
| 150 步全量训练 | token 级输入 | M1 pos_std 0.0005→0.0023（4.3×，未达标） |
| 300 步长训练 | 150 步结果 | M1 pos_std 0.0005→0.0026（4.9×，仍未达标） |
| E1 语义编码可训 | 300 步结果 | M1 pos_std 0.0005→**0.0045（9×）** ✅ |

### 2.4 周期联动与依赖（要素④）

- **P48 → P49**：P48 完成 I 头内部位置分辨（V→I 直注 + position_mix）；P49 补齐输入侧 token 级结构，两者叠加才构成完整"序列意图协议"闭环
- **P49 → Phase 11**：意识上传前，"意图→认知矩阵"链路需完整可审计——token 级序列输入是链路输入端的最终形态

### 2.5 适用硬约束（要素⑤）

- 四头机制不变（Q+K+V+I 架构，不得回退 nn.MultiheadAttention）
- W_I / intent_weight_net / intent_bias_mlp 参数保护（不得外部注入权重）
- 补丁方法论（最小 diff，改动可回退）
- L16 文档联动注册 / L8 动态激活优雅降级 / L13 失败登记

### 2.6 可复用已完成成果（要素⑥）

- `_tmp_verify_p49_token_seq.py`（P49 验证脚本，支持 `P49_STEPS`/`P49_TRAIN_EMB` 环境变量）
- `text_to_token_sem()`（token 级序列语义编码，可接入实际训练路径）

---

## 三、验证方案与量化指标

| # | 指标 | 度量 | 目标 |
|---|---|---|---|
| M1 | 位置区分度 | `intent_protocol_seq` 各位置 std（pos_std） | >5× 未训练基线 |
| M2 | 生成质量 | avg_len / cjk 比例 / diversity | avg_len>10、cjk>0.5、diversity>0.3 |
| M3 | 逐位注入回归 | 协议单位置扰动下 early/late diff | early≈0、late>1e-3 |
| M4 | 输入形态对照 | 复制序列 pos_std vs token 序列 pos_std | 复制 < token×0.5 |

验证脚本：`_tmp_verify_p49_token_seq.py`，报告 `p49_token_seq_verify.json`。

---

## 四、执行结果记录

| 实验 | 结果 | 备注 |
|---|---|---|
| P49 基线（150 步，语义不可训） | 4/5 | pos_std 0.0005→0.0023（4.3×，M1 未达标）；生成不坍缩 avg_len=66.6；M3 late=3.6e-2；M4 复制=0.0003 vs token=0.0023 |
| P49 长训（300 步，语义不可训） | 4/5 | pos_std 0.0005→0.0026（4.9×，仍差 5× 目标 0.002675 一点）；M3 late 强化到 2.68e-1；loss 进入平台期（7.99） |
| **P49-E1（300 步，语义编码可训）** | **5/5 ✅** | **pos_std 0.0005→0.0045（9×）**；生成 avg_len=70.8、cjk=0.97、diversity=1.0；**M3 late 强化到 1.44**（可训后逐位注入信号强 5 倍）；M4 复制=0.0005 vs token=0.0045 |

---

## 五、关键结论

1. **输入形态是关键**：token 级序列（embedding 序列）比整句复制序列多提供位置结构来源（对照差 7.6~9×）——即使不训练也成立（基线 0.0023 vs 复制 0.0004）
2. **语义编码可训是决定性因素**：仅增加训练步数（150→300）pos_std 停滞（4.3×→4.9×）；开启 embedding 梯度回传后突破（9×），且逐位注入信号增强 5 倍（0.27→1.44）——**embedding 需参与训练才能真正驱动 I 头位置分辨**
3. **生成稳定性保持**：全部实验中生成均不坍缩（avg_len 64~71、cjk 0.97、diversity 1.0），token 级输入未破坏解码器输出

---

## 六、遗留与风险

- **风险 1（embedding 可训的副作用）**：共享 embedding 层被四头输入和解码器输出双向更新，可能引入表示漂移；需在真实长训链路上监控生成质量。缓解：验证脚本已保留 `P49_TRAIN_EMB=0` 对照开关
- **风险 2（训练耗时）**：可训 embedding 增加参数空间，P43 长训耗时可能上升；缓解：渐进式步数（`P49_STEPS`）
- ~~**待办（输入改造持久化）**~~：✅ **已由 P50 解决**（见 [P50 token 级序列输入持久化专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/P50_token级序列输入持久化专项方案.md)：bridge 新增 `text_to_token_seq` 生产方法，三处真实训练调用点替换整句复制，验证 4/4 通过）
