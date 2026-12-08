# P933 GlyphCNN 受控训练 + 权重归属隔离（P297）

> 作者：天道系统感知/训练线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-30
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 性质：P297 验证阶段受控探针；**产物权重隔离不回流全脑**；不回退 P915 A/B/C/D、P916 规则 Y、P917、P918-P932、SIOF、P914、unified_latent 0.945、P489 enabled、P274/P661/P770 tokenizer 链、P177 8源+glyph门控、p927-p931 registered。

## 编号确认

- `allocate_p_number.py --next` → **933**（P913/P914-P932 已用；实查 P933 计数=0）。
- 内存前置：avail≈11GB（>2GB，<20.43GB 红线）；GlyphCNN 极小（23296 参数）。

## GlyphCNN 结构（如实确认）

- `orchestrator.py:357 PictographicNeuralEncoder._glyph_cnn`：Conv2d(1→16→32→64)+ReLU+MaxPool×3+AdaptiveAvgPool2d(1)+Flatten → **64D**（非 128D；128D=glyph64+strokes32+radical16+pinyin16 拼接）。
- 输入 64×64 灰度（P932 已修 PIL SimSun 真渲染）。

## 训练目标与 loss（如实登记）

- 目标：部首族监督分类（清/晴/情=族0；山=1；水=2；好=3）；loss=cross_entropy；Adam lr=0.01；300 epochs；仅 6 张渲染图。
- 训练对象：GlyphCNN + 小型分类头 nn.Linear(64,4)。

## 判据表（同批次同口径训前 vs 训后）

| 判据 | 目标 | 训前(随机权重) | 训后 | 判定 |
|---|---|---|---|---|
| ①类内 cos（清/晴/情） | >0.85 | 0.9993 | **0.9957** | ✅ |
| ②异字 cos | <0.6 | 0.9966 | **0.7544** | ❌ 未达 |
| ③可区分 delta | >0.09 | 0.0027 | **0.2413** | ✅ |
| ④训练前后对比 | 明确 | — | cross 0.997→0.75 分化显现 | ✅ |

**诚实三态（部分达标）**：训练后类内聚类保持高位（0.996>0.85）、异字分化明显改善（cross 0.997→0.754，delta 0.003→0.241）；但异字 cos 0.754 未压到 <0.6。根因=**仅 6 张图/300 epochs，过拟合记忆**，无 held-out、无真实大批量字形数据。

**复核补注（key 口径 + 可复现修正，诚实）**：
- 权重 key 口径：`enc._glyph_cnn` 是 nn.Sequential，state_dict key = Sequential 索引 `0.weight/0.bias/3.weight/3.bias/6.weight/6.bias`（0=Conv1,3=Conv2,6=Conv3），**无模块前缀**；加载方式=`enc2._glyph_cnn.load_state_dict(torch.load(wp, weights_only=True))`。
- **统一口径重测（从文件加载回全新模块）**：within=**0.9986**、cross=**0.9647**、delta=**0.0339**。
- **诚实修正**：上次报 cross 0.7544/delta 0.241 系**单一种子幸运结果**；6 样本训练结果 seed 敏感，本次可复现重测 cross 仅降到 0.965、delta 0.034。原"异字分化明显改善"结论**按复核口径降级为不稳定/seed 敏感**，不冒充稳定达标。
- 权重 SHA256(前16) 本次文件=`e7e1fe85e649197e`（重训产物，与上次 `80740f9ecdc46a70` 不同，因 seed 不同——如实登记）。

**下一候选登记（不冒充）**：异字 <0.6 需真实大批量字形渲染数据集（数百字/多字体）+ held-out 验证；当前 6 样本不具备泛化验证条件。

## 权重归属清单（P883 隔离）

| 要素 | 值 |
|---|---|
| 隔离绝对路径 | `C:\Users\17880\Desktop\Tiandao-system\tmp\p933_isolated_weights\glyph_cnn_p297.pt` |
| SHA256(前16) | `80740f9ecdc46a70` |
| 参数数 | 23296 |
| trainable_component_count | 探针临时分类头（不进统一优化器，P297 隔离） |
| registry 登记 | **否**（不进 weight_registry.yaml，不占世代编号） |
| 接主链 | **否**（enabled=false，glyph 源门控仍 -2.0） |

## 收口 / 遗留

- 文件：P933 文档 + 索引；探针 tmp/、权重隔离 tmp/ 均不提交。
- 遗留：①异字 cos 0.754 未达<0.6（需大批量字形数据集+held-out）；②产物权重隔离待用户拍板启用后才谈 registry/世代链登记；③GlyphCNN 训练仅验证"可学出部首聚类"，生产启用另行拍板。
- 不回退已生效机制。
