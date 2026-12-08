# P709 bridge Δ键归属核验

> 作者：AI 代理（组织者整合成稿）｜ 日期：2026-10-14
> 文档溯源：证据全部为直接字节级扫描与快照 manifest 对比（S27/S28），非推断；本文件为组织者整合版（替换实现方骨架版）。
> 前置：P708 未决两说（bridge loss 移动但模块键不在 gen_009 Δ=19）——本专项裁定。

## 0. 摘要

**裁定②成立（决定性直接证据）**：MultimodalLanguageBridge 的参数（perception_to_prefix/prefix_gate/perception_align/language_align）位于写盘分片 **chunk 4——该 chunk 在 S27→S28 间 hash 未变（未演化）**；且 e2e 桥（e2e_language_bridge/E2ELanguageBridge/compute_e2e）在写盘分片集中**不存在任何参数**。结论：显示的 bridge loss 移动（2.1430→2.1609→2.1403）既不对应 MultimodalLanguageBridge 模块权重演化、也不对应任何写盘集内桥参数的演化——它是**批次值变化（input_ids→text 真实文本入键）驱动的 loss 数值响应信号（数据管线到达），非权重演化信号**。bridge 的权重层覆盖**未达成**。

## 1. 方法

1. **manifest 对比**：`tmp/p708_s27` vs `tmp/p708_s28` 两 manifest 逐 chunk hash 对比 → 变化 chunk={0,1,6}，未变 chunk={2,3,4,5}；S28 manifest created_at=15:19:26（写盘发生）
2. **键定位**：NSHD 分片格式实证（magic `NSHD`+v1，键名以明文 ASCII 存于分片）→ 字节级扫描各 chunk 中的组件参数名出现频次
3. **裁定逻辑**：bridge 参数所在 chunk 未变 → bridge 权重未演化（无需张量级对比，chunk hash 已定）

## 2. 证据表（字节级扫描结果）

| 参数名 | 所在 chunk | chunk 状态（S27→S28） | 演化判定 |
|--------|-----------|----------------------|----------|
| perception_to_prefix（bridge） | chunk 4 | **SAME（未变）** | ❌ 未演化 |
| prefix_gate（bridge） | chunk 4 | **SAME（未变）** | ❌ 未演化 |
| perception_align（bridge） | chunk 4 | **SAME（未变）** | ❌ 未演化 |
| language_align（bridge） | chunk 4 | **SAME（未变）** | ❌ 未演化 |
| e2e_language_bridge / E2ELanguageBridge / compute_e2e | 全 chunk 无命中 | — | 写盘集内**不存在** |
| four_head_attention | chunk 0（CHANGED，84 命中）+ chunk 6（CHANGED，28 命中） | 变化 | ✅ 真实演化（基准） |
| language_four_head | chunk 1（CHANGED，173 命中） | 变化 | ✅ 真实演化（基准） |
| causal_reasoning | chunk 0（CHANGED，15 命中） | 变化 | ✅ 真实演化 |
| kv_merge | chunk 1（CHANGED，8 命中） | 变化 | ✅ 真实演化 |
| amygdala | chunk 0（CHANGED，24 命中） | 变化（chunk 级） | ⚠️ chunk 变化系同 chunk 内活跃键所致，amygdala 本身未定（非本专项范围） |

## 3. 裁定

| 两说 | 判定 | 证据 |
|------|------|------|
| ①bridge 可训练参数即投影/融合子模块，Δ 键即其参数=权重层覆盖成立 | ❌ 不成立 | bridge 参数在 chunk 4（未变 chunk），不在 Δ=19 变化键集中 |
| ②显示 loss 走 e2e 路径（compute_e2e_loss），bridge 模块未在写盘层演化 | ✅ **成立** | bridge 参数未演化 + e2e 桥无参数在写盘集 |

**补充结论**：显示的 bridge loss 移动=批次值变化驱动的数值响应（数据管线到达证据），桥自身与 e2e 桥在权重层均无演化——P708 的"bridge 移动"需按此重新定性：**注册+值响应达成，权重演化未达成**。

## 4. 基准对照（组件权重演化判定基准）

four_head_attention/language_four_head 的参数所在 chunk 全部为变化 chunk（hash 变化）→ 它们的 loss 移动对应真实权重演化（"组件权重演化"基准成立）；bridge 不满足该基准。

## 5. 写盘两源矛盾核验（顺带）

- S28 manifest created_at=**15:19:26**（变化 chunk=0/1/6）→ 写盘成功发生在 15:19:26
- 持久日志 15:19:40「[P690] 落盘跳过: run_id=R0001 组件=0 无可训练参数」=**写盘成功后的第二次尝试**（进程失联前窗口），非首次写盘
- **矛盾时序化解**：成功在先、跳过在后（资源饥饿态/进程消亡期），两源均为真；manifest 差异与 80/1746 落盘行一致

## 6. 下一步修复建议（给主线）

1. **bridge 训练实化**：若需 bridge 权重演化——将 MultimodalLanguageBridge 的 train_step 输出 loss 的梯度实际接到其参数（当前 train_step@342 的 loss 未使 chunk 4 参数变化：需核查 loss 是否 detach/无梯度路径/参数未入优化器）；或按 P652 专喂语义将 e2e 输入链值真实化后使 bridge 参数入优化器训练集
2. **显示 loss 语义标注**：训练循环显示的 multimodal_language_bridge loss 系值响应信号，应在日志/文档标注"值响应非权重演化"，避免误读为覆盖达成

## 7. 结论

- **裁定②成立**（决定性：chunk 4 未变 + e2e 桥无参数在写盘集）
- **P708 遗留项闭环**：bridge Δ 键归属已裁决（模块未演化）；跳过行矛盾时序化解（成功 15:19:26 在先）
- **未决（供下一轮）**：bridge 训练实化方案（上 §6.1）需用户拍板；amygdala 真实值实证（用户配合清单已备）
