# token 级序列输入持久化专项方案（P50）

> **文档版本**：v1.0.0
> **文档层级**：Phase 10-算法治理（P49 后续专项）
> **日期**：2026-08-07
> **状态**：✅ 已完成（P50 持久化验证 4/4 通过）
>
> **联动文档（Phase 10 ←本专项→ Phase 11 连续链）**：
> - [全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md)（注册入口）
> - **上周期**：[P49 token 级序列输入专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/P49_token级序列输入专项方案.md)（token 级序列输入 + 语义编码可训验证 5/5，遗留"输入改造持久化"待本专项）
> - **关联设计**：[P48 序列意图协议专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/P48_序列意图协议专项方案.md)（V→I 直注 + position_mix + 序列协议 3D 注入）
> - **Phase 11（下周期前瞻）**：意识上传（核心算法全部达到可审计状态后，意识态反向接通）

### 立项声明（P0-C 立项闸门）

- **输入来源**：P49 遗留待办——验证通过后需把 `text_to_token_sem` 方式的 token 级序列输入接入实际训练路径（`_text_to_semantic` 替换或新增），真实训练链路复测
- **主线相关度**：核心主线——意图→认知矩阵链路。验证级 token 序列若不持久化，真实训练仍走整句复制，四头位置分辨无法在生产链路兑现
- **转正路径**：bridge 新增 `text_to_token_seq` 方法 → 三处训练调用点替换 → 验证 + 登记

---

## 一、验证结论回顾（P49，2026-08-07）

**已有证据（[p49_token_seq_verify.json](../../data/training_cache/p49_token_seq_verify.json)）**：

| 验证项 | 结果 | 结论 |
|---|---|---|
| P49 基线（150/300 步，语义不可训） | 4/5 | pos_std 4.3×/4.9× 未达标（目标 5×） |
| P49-E1（300 步，语义编码可训） | 5/5 ✅ | pos_std **9×** 达标；M3 逐位注入信号强 5 倍 |
| M4 输入形态对照 | ✅ | token 序列 vs 整句复制差 7.6~9× |

**核心结论**：token 级序列输入 + 语义编码可训是 I 头位置分辨的完整条件。但验证脚本内实现未接入真实训练路径——真实训练（training_engine/unified_phase_patch）仍用 `_text_to_semantic` 整句复制。本专项完成持久化。

---

## 二、六要素（强制链）

### 2.1 本周期目标（要素①）

| 阶段 | 目标 | 出口条件 |
|---|---|---|
| P50 | token 级序列输入持久化：bridge 新增方法 + 训练调用点替换 | V1 形态正确 + V2 训练链路可跑 + V3 embedding 梯度回传 + V4 L8 降级保留 |

### 2.2 上一周期已完成内容（要素②）

| 成果 | 证据 | 对本专项的意义 |
|---|---|---|
| P49 验证链路 | P49 方案 + p49_token_seq_verify.json | `text_to_token_seq` 逻辑已在验证脚本验证，本专项迁移到 bridge 生产方法 |
| P48 序列协议 3D 注入 | concept_decoder_tf.py | decoder 逐位注入通道就绪，token 序列直接受益 |
| 统一 e2e 优化器含 core 参数 | training_engine.py `_build_unified_optimizer` L635 `params += list(core.parameters())` | embedding 可训条件天然满足（无需改优化器） |

### 2.3 任务分解与依赖（要素③）

| 任务 | 依赖 | 说明 |
|---|---|---|
| bridge 新增 `text_to_token_seq` | — | tokenize → embedding → `(1,n,d)`，trainable 开关，L8 降级整句复制 |
| 替换 `_perception_loss` 调用点 | 方法就绪 | unified_phase_patch.py L153-158 |
| 替换 `_dream_loss` 调用点 | 方法就绪 | unified_phase_patch.py L220-224 |
| 替换 `_compute_unified_language_loss` 调用点 | 方法就绪 | training_engine.py L454-461 |
| P50 验证 | 以上全部 | V1-V4 冒烟验证 + 报告落盘 |

### 2.4 周期联动与依赖（要素④）

- **P49 → P50**：P49 证明"token 级序列 + 可训"有效；P50 将验证结论沉淀为生产代码路径，闭合"验证→落地"缺口
- **P50 → Phase 11**：意识上传前，四头意图链路训练输入形态统一（token 级序列），生成/训练分布一致

### 2.5 适用硬约束（要素⑤）

- 四头机制不变（Q+K+V+I 架构，不得回退 nn.MultiheadAttention）
- W_I / intent_weight_net / intent_bias_mlp 参数保护（不得外部注入权重）
- 补丁方法论（最小 diff：新增方法 + 替换调用点，不重构推理路径）
- L8 优雅降级（embedding 不可用 → 整句复制，行为不变）
- L16 文档联动注册 / L13 失败登记

### 2.6 可复用已完成成果（要素⑥）

- `text_to_token_seq`（新增 bridge 生产方法，`trainable` 开关 + L8 降级）
- `_tmp_verify_p50_persist.py`（持久化验证脚本）

---

## 三、验证方案与量化指标

| # | 指标 | 度量 | 目标 |
|---|---|---|---|
| V1 | 序列形态 | `text_to_token_seq` 返回 shape | `(1,n,d_model)`，dim=3，末维=d_model |
| V2 | 训练链路 | compute_e2e_loss 30 步 | ≥10 步无异常，loss 有限 |
| V3 | 可训回传 | embedding.weight.grad | 非零（梯度穿透语义编码） |
| V4 | L8 降级 | embedding 置 None 后调用 | 回退 `(1,4,d)` 整句复制，不 crash |

验证脚本：`_tmp_verify_p50_persist.py`，报告 `p50_persist_verify.json`。

---

## 四、执行结果记录

| 实验 | 结果 | 备注 |
|---|---|---|
| P50 持久化验证 | **4/4 ✅** | [p50_persist_verify.json](../../data/training_cache/p50_persist_verify.json)：V1 `(1,24,64)` token 级序列；V2 30 步全链路可跑（loss0=11.349）；V3 **embedding 梯度回传接通**（w_i=True emb=True）；V4 embedding 置 None 降级整句复制 `(1,4,64)` 成功 |

---

## 五、关键结论

1. **持久化闭环**：token 级序列输入已从验证脚本沉淀为 bridge 生产方法，三处真实训练调用点（感知/梦境/统一语言）全部替换整句复制
2. **可训条件天然满足**：统一 e2e 优化器已含 `core.parameters()`，embedding 梯度回传无需额外接线（V3 实证 w_i 与 emb 梯度均非零）
3. **L8 降级完整**：embedding/tokenize 任一步失败 → 回退整句复制序列，行为与改造前一致（V4 实证）

---

## 六、遗留与风险

- **风险 1（推理/训练输入分布差）**：推理路径 `generate_with_intent` 仍用单语义向量 `(1,1,D)`（非 token 序列）；训练 I 头学到 token 级位置分辨，推理时输入分布不同。缓解：推理 intent 是"整句意图"语义（广播路径），与训练 token 序列互补；若需对齐需额外推理侧验证（P51 候选）
- **风险 2（embedding 表示漂移）**：共享 embedding 被四头输入和解码器输出双向更新；300 步验证未现异常，真实长训需监控生成质量（P49 遗留风险 1 延续）
- **待办（真实长训复测）**：在 P43 长训链路（≥300 步真实语料）复测 token 级输入下的生成质量与 pos_std 保持——P51 候选方向
