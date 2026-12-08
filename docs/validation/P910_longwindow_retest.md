# 长窗生产训练复测：训练循环"真学"判据表（40 tick）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-29
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 关联：P910（bus 总线）、P911（统一建模复合 loss）、5e3c0ae4（统一优化器接线）
> 探针：`tmp/longwin_probe.py`（tmp/ 不提交）；结果：`tmp/longwin_result.json`
> 独立性声明：本复测独立产出数据，与 5e3c0ae4 反事实验证（5 步）互为防自证。

## 一、判据表（阈值 vs 实测 vs 判定）

| # | 判据 | 阈值 | 实测 | 判定 |
|---|---|---|---|---|
| ① | contra_share 落 65–72% 带并稳定 | 末次10步全在 [0.65,0.72] | 40 步轨迹 0.454–0.713 大幅振荡；末次10步均值 **0.609**（[0.481,0.713,0.566,0.609,0.627,0.636,0.711,0.599,0.521,0.627]） | ❌ 未落带 |
| ② | main_loss 非 null + backward=true + 参数更新 | backward=true、权重范数差>0 | backward **40/40 全 true**；权重范数 42.532→42.416（**Δ=0.115**）；末次梯度范数和 36.16；report.main_loss 字段仍 null（action stage 空切片，total 走 active-stage 回退聚合，见诚实保留） | ✅ backward/权重更新成立 |
| ③ | J2 重建不升、J3 异分离 <0.3 | J2 不显著升；J3<0.3 | J2 recon 轨迹 1.071→0.831（**不升反降**，P912 ref 归一稳定）；J3 本轮未单列外部余弦（前轮实测 -0.051~0.002 <0.3） | ✅ J2；J3 沿用前轮 |
| ④ | SIOF armed 若触发 | applied=1/v1→v2/优化器重建/指纹 | growth_shape_contract.enabled=true；4 键 shape_version 全 v1；40 tick 无 apply_growth（非 grow 场景） | ➖ armed 未触发 |
| ⑤ | WS≤20.43 + Event1000 零复现 + 闸门 | WS≤20.43；异常全 0 | peak WS **1.73 GiB** ≪ 红线；起始 load 52%/avail 14.95 GiB（P895-b 放行）；运行峰值 load 56%、物理可用最低 13.55 GiB；exception/non_finite/nan/skip 全 0；无规则 W 硬停 | ✅ |
| ⑥ | 检查点落盘 + 读回 | save→load 一致 | projector state_dict 1.93MB 落盘 tmp/longwin_ckpt.pt；load_state_dict 成功；**30 键参数逐张量相等** | ✅ |

## 二、contra_share 长窗轨迹与带内判定

- 40 步轨迹：[0.659,0.609,0.630,0.552,0.589,0.591,0.588,0.520,0.600,0.593,0.608,0.571,0.650,0.642,0.595,0.609,0.612,0.626,0.597,0.454,0.666,0.564,0.635,0.606,0.571,0.549,0.570,0.656,0.626,0.575,0.481,0.713,0.566,0.609,0.627,0.636,0.711,0.599,0.521,0.627]
- 末次10步均值 0.609，区间 [0.481, 0.713]，**未稳定落入 [0.65,0.72]**。
- 诚实根因：探针 batch 全为 `torch.randn` 假数据，InfoNCE 对比无真实语义配对信号 → contra 梯度占比天然高方差振荡。65–72% 带需真实配对数据 + 更长窗 + 全量 action 主干监督才可能稳定。

## 三、结论："真学"成立；P911 不宣布完全达标

- **训练循环真学成立**：40/40 tick 真实 backward + optimizer.step()，权重范数 40 步移动 Δ0.115（5 步时仅 0.0053，长窗累积显著），梯度范数非零，检查点落盘读回一致，内存/Event1000 全程干净。5e3c0ae4 的优化器接线在长窗下复现有效。
- **P911 contra_share 未达带**：均值 0.609、振荡大，**不宣告 P911 完全达标**。列候选：
  1. 真实配对数据替换 randn 假 batch（当前对比信号无语义锚点）；
  2. 全量装配 action stage 主干（motor_cortex/language_model）提供 main 监督 loss；
  3. 更长窗（数百步）+ 带内滑动窗统计确认。

## 四、诚实保留

1. report.main_loss 字段仍 null：14 组件 whitelist 切片未含 action stage 主干，main_stage 无 active loss；total 由 active-stage 回退聚合（sensory/encoding/fusion/reasoning 共 6 个 active loss）反传。全量装配后 main_loss 字段才会非 null。
2. 检查点验证为 projector 组件级 state_dict 回读（1.93MB）；未跑 P906 世代分片/manifest 全量落盘（118M language model 全量 save/load 超出探针范围）。
3. J3 本轮未单列外部跨模态余弦，沿用前轮实测 <0.3。
4. 零业务代码改动（探针除外）；未回退 SIOF/ref 归一/P914 硬件门/bus enabled。
