# P705 批次schema对齐修复

> 作者：AI 代理 ｜ 日期：2026-10-14

## 修复前
L218 buffer ready 采样；L230 空则合成批；L238 use_real_sensors=false→真实数据路径关闭。

## 修复设计
启用真实传感器路径（config use_real_sensors=true）+ L267 key_map 已覆盖 image/audio/wifi/touch。
modular_attention 边界：设计未接线，不喂。

## 验证
boot 后六组件 loss 全变、gen_005 Δ 键含四组件。

## 端到端追踪（2026-10-14）
离线无法实例化组件跑 forward 判 loss 公式依赖性——结论留待验证方 boot 日志（R0001 时 batch keys + 四组件 loss 行）闭环。
本线无代码改动。
## 静态读判定（2026-10-14）
amygdala_trainable_mixin.py L104: 上游缺失时 loss=torch.tensor(0.0,requires_grad=True)——硬零。
L124: vad_loss=mse(pred,tgt)，tgt 来自 batch。
判定=B（上游键缺失时设计硬零，非数据门完全脱节）。
## 终局判定（2026-10-14）
multimodal_engine.py L331 loss=fused.pow(2).mean()（自监督）。
两轮修复后 loss 仍严格恒定=组件未注册进训练现场（注册态差异 60/1231），批次供给无法作用。
收口：P704归因修正=组件未注册训练现场，覆盖2/6为架构现状。
## gen_005 Δ 键证据
S12-S11 changed=17 键（投影层，无 perception/amygdala/bridge）=三组件未注册训练现场铁证。