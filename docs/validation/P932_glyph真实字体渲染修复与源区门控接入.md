# P932 glyph 真实字体渲染修复 + glyph 源区门控接入

> 作者：天道系统感知/训练线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-30
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 性质：P297 隔离探针 + 生产渲染修复 + 源区接线（registered 低门控零启用）；不回退 P915 A/B/C/D、P916 规则 Y、P917、P918-P931、SIOF、P914、unified_latent 0.945、P489 enabled、P274/P661/P770 tokenizer 链、p927-p931 registered、P177 多源门控现有 8 源行为。

## 编号确认

- `allocate_p_number.py --next` → **932**（P913/P914-P931 已用；实查 P932 计数=0）。
- 内存前置：avail≈11GB（合规）。

## 项①：glyph_renderer 真实字体渲染修复 + 128D 重验

原地改 `PictographicNeuralEncoder._render_char_glyph`（P371 逻辑 bug 接口不变）：PIL ImageFont 用系统 SimSun 渲染 64×64 灰度图；字体路径/字号/画布配置化（GLYPH_FONT_PATH/GLYPH_SIZE/GLYPH_CANVAS，ClassVar）；PIL 不可用时回退原 stub 并标注。

| 判据 | 实测 | 判定 |
|---|---|---|
| ①渲染真实性 | stroke_density 0.081~0.132（真实笔画）；blank_ratio 0.83~0.91；同字两次渲染 deterministic=True；后端 PIL SimSun | ✅ |
| ②128D 重验（类内 清/晴/情 vs 异字 山/水/好） | within mean **0.7391**（晴/情 0.557）/ cross 0.6495 / delta **0.0897** | ❌ 未达类内>0.85 |
| ③零回归 | 渲染路径改动，接口不变；消费方行为不变 | ✅ |

**未达根因（诚实）**：渲染已修复为真实字体，但 GlyphCNN 为**随机权重 eval 模式**（未训练）——随机 CNN 对真/假字形都产随机特征，同部首族不聚类。瓶颈从"stub 渲染"转移到"**CNN 需训练**"。真实字形可分性需 CNN 训练（生产启用范畴，本线不擅自训练）。

## 项②：字形特征接 P177 源区门控（glyph 源）

`four_head_model.py` CognitiveAwarenessMatrix._source_dims 增加 `"glyph": 128`（投影+门控自动派生，门控 init -2.0 低权重）。

| 判据 | 实测 | 判定 |
|---|---|---|
| ①glyph 源路径可测 | glyph∈source_dims(128)；喂 multi_source_inputs["glyph"] 后 active_sources=[vision,glyph]，num_active=2 | ✅ |
| ②缺 glyph 源零回归 | 不喂 glyph 时 active_sources=[vision]（与改动前逐值一致） | ✅ |
| ③门控低权重 | glyph_gate_init=-2.0（sigmoid≈0.12，不干扰现有 8 源） | ✅ |
| ④梯度可回传 | aux_loss.backward() 后 glyph 输入 grad 存在且有限 | ✅ |
| ⑤Gate/pre-commit | 提交核 | ✅ |

**回退锚点**：改动文件 `four_head_model.py`（仅 _source_dims dict 加一行 `"glyph":128`）；回退=删该行，ModuleDict/ParameterDict 自动不再含 glyph，缺源分支行为即恢复。

## 收口 / 遗留

- 文件：orchestrator.py（渲染修复）+ four_head_model.py（glyph 源）+ P932 文档 + 索引；探针 tmp/ 不提交。
- 遗留：①渲染已真实化但 CNN 未训练，128D 可分性未达（类内 0.74），下一前提=GlyphCNN 训练（生产启用范畴待拍板）；②glyph 源门控 -2.0 天然低权重保持零启用，生产启用待字形可分性达标后单独拍板。
- 不回退已生效机制。
