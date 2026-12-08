# P701 modular_attention loss=0 归因

> 作者：AI 代理 ｜ 日期：2026-10-14

## 组件身份
modular_attention 是 transformer 变体模块（src/common/L4_1_models/transformer/variants/modular_attention.py），非 P361 六组件训练集成员。

## loss=0 归因
- gen_003 20 Δ 键无 modular_attention.*——其参数从未进入训练现场 trainable_comps。
- 结论：**设计预期**（非六组件集，loss=0 因未接线进 unified_train_step，非训练失效）。
- 登记说明：modular_attention 作为变体实现存在，不参与当前六组件联合训练。

## gen_004 产出+跨代判定（2026-10-14）
- Δ=S6−S5：delta_norm=29.58，稀疏 37280/433M，delta keys=16。
- 跨代：gen_003=36.13 vs gen_004=29.58，差 18%<30% → **判稳**。
- 阈值方案：维持稀疏 delta（仅非零键，本已极稀疏 16/1274 keys），无需额外上调阈值。
- 三代锚点：gen_002=11311.98 / gen_003=36.13 / gen_004=29.58。