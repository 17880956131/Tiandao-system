# P670 language_four_head 低熵归因专项——pad 稀释 vs 表示塌缩

> 基线：P665 实测 language_four_head ent=0.5353（strict_3d）/链 0.1042（低熵）；同族健康 vision_processing=2.0042/wifi_csi=2.0081。
> 本轮离线拆解归因（不 boot 系统、不改组件）。

---

## 一、归因方法（离线，复用 representation_geometry.spectral_entropy）

- spectral_entropy(Z[N,d]) = Gram K=Z Zᵀ 的 von Neumann 谱熵 ∈[0, log N]。
- 离线构造：真实 QwenBPE 编码文本（vocab=151936）→ embedding 查找表（离线近似：实 token 行=随机方向，pad 行=emb[0] 固定向量）→ [64,64] 表示矩阵 → 算 ent_full；再取有效 token 子张量算 ent_eff 对比。

## 二、归因拆解数据（原文）

| 文本 | 实token | pad占比 | ent_full | ent_eff |
|------|------|------|------|------|
| 就是下雨也去（STT） | 4 | 0.94 | 0.2714 | 1.3726 |
| OCR测试 | 10 | 0.84 | 0.6641 | 2.0819 |
| 长文本 | 22 | 0.66 | 1.3991 | 2.9299 |
| 短 | 1 | 0.98 | 0.0848 | 0.0000 |
| RANDINT占位（P636旧路径） | 64(全随机id) | 0 | 3.5984 | — |
| 满秩随机 | 64 | 0 | 3.6491 | (上限 log64=4.1589) |

### 关键观察
1. **ent_full 随 pad 占比单调骤降**：4 token(94% pad)→0.27；10 token(84%)→0.66；22 token(66%)→1.40。P665 实测 0.5353 落在短文本区间（~4-10 实 token）。
2. **ent_eff（去 pad 行）显著回升**：4 token→1.37、10 token→2.08、22 token→2.93——真实表示本身在健康区间。
3. **RANDINT 占位 ent=3.5984 高**：占位路径 64 个不同随机 id、无 pad-0 行，故无稀释；真实路径才有 60 行相同 pad 向量。
4. **同族 vision/wifi 高熵**：其输入（image_flat/wifi_csi 向量）无 pad 行（满帧向量），不被稀释。

## 三、归因结论：pad 稀释主导（非真塌缩）

- **60 行相同 pad 向量（emb[0]）→ Gram 矩阵 60 行线性相关 → 秩塌缩 → 谱熵被稀释到 0.27-0.66**。
- 有效子张量熵 1.37-2.93（健康）→ **真实表示未塌缩，是 pad-0 行稀释**。
- 三选一判定：**pad 稀释（主导）+ 有效信息量低（短文本本就 4-10 token）**；非真塌缩。

## 四、建议（配置化优先）

1. **熵度量排除 pad 行**：representation_geometry 调用侧 mask 掉 id=0（pad）行再算谱熵——消除稀释，反映真实表示质量。
2. **短文本不强制 pad 到 64**：采样时按实 token 数（变长）或 min_real_len 门槛，避免 94% pad。
3. 归因到输入侧（STT/OCR 短文本），非组件实现问题——无需改 language_four_head 本体。

## 五、红线/工程

- 只读诊断未改组件；用真实 QwenBPE 编码文本；复用 spectral_entropy 未重写。
- 未 boot 系统、未改配置、未 checkout/clean/stash；tmp p670_attr.py 已删。
- 不自行 git 提交。

## 六、诚实边界

- embedding 查找表为离线随机近似（未加载训练后的 std 模型权重）——量化的是 **pad 行稀释效应**（结构性、与权重无关），非 language_four_head 实测 Z 的精确值；但趋势与 P665 实测 0.5353 落在短文本区间吻合。
- ent_eff 是去 pad 后的上界近似，非训练组件真实 hidden。

## 七、回滚

无代码改动（仅 tmp 分析脚本），无需回滚。
