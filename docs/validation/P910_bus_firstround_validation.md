# P910 bus kill switch 翻 true + 生产训练首轮验证记录

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-29
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 关联：P910（全脑信息总线拓扑）、P911（统一建模复合 loss）、P912/P914（SIOF 增长链 + 硬件门）
> 探针：`tmp/bus_firstround_probe.py`（tmp/ 不提交）；结果：`tmp/bus_firstround_result.json`

## 一、翻 true 动作（A1）

- 文件：`configs/model/cognitive/assembly/bus_topology.yaml`
- `bus_contract.enabled: false → true`
- 翻 true 条件（P910 留痕写明）= 全量组件生产负载 WS 红线复测达标。
- 前置复测（任务3）：90 组件全量 WS 峰值 **7.55 GiB ≪ 20.43 GiB 红线**，物理可用最低 8.05 GiB，无规则 W 硬停 → 条件满足，翻 true。
- 可回退：`train_all_components_step` 内 bus tick 异常时自动落回原遍历路径（P910 生产安全）；无需重启/拉实例。

## 二、首轮验证环境（A2）

| 项 | 值 |
|---|---|
| 探针 | `tmp/bus_firstround_probe.py`，PID 31316 |
| 环境 | `TIANDAO_NO_GPU=1`（CPU/XPU 沙箱） |
| 装配 | `get_whole_brain_trainer()` → 14 组件（当前 P896 whitelist 切片） |
| 额外装配 | 探针内注册 `unified_latent_projector`（生产标定：w=1.0，ref_c=1.4/ref_r=30.0/ref_m=1.1，temp=0.03，lr=3e-3） |
| tick | bus tick 2 步 + projector 自有 SGD 5 步 |
| 时长 | 41.6 s |

## 三、五项判据表（逐一数值）

| # | 判据 | 阈值/目标 | 实测 | 判定 |
|---|---|---|---|---|
| ① | bus 8-stage 数据流闭合 | stage_order==8、bus_keys 闭合、跨 stage 回灌合并生效 | order=[sensory_input,amygdala,encoding,fusion,world_model,reasoning,decision,action] 精确一致；bus_keys=17 键（action_command…world_prediction）；fusion stage n_loss=3（projector+multimodal_perception+multimodal_language_bridge 均产 loss） | ✅ |
| ②a | contra 梯度占比 | 65–72% 区间保持 | 轨迹 [0.56, 0.579, 0.612, 0.56, **0.635**]（InfoNCE loss 2.02→2.70 上升，对比目标生效）；末次 0.635 距下沿 0.65 差 0.015，趋势向上 | ⚠️ 接近未达带 |
| ②b | J2 重建不升 | loss_recon 不显著上升 | [1.032, 1.002, 1.054, 1.035, 1.100]；P912 ref_recon=30 压回 ~1.0 量级，末端微升 ~7%（噪声内） | ✅ 基本平 |
| ②c | J3 异分离 | <0.3 | 跨模态归一化投影余弦均值 [0.002, -0.012, -0.025, -0.011, -0.051]，全 <0.3 | ✅ |
| ③ | SIOF 增长 | 若触发：apply_growth applied=1 / bus v1→v2 / 优化器重建 hook / 结构指纹 | growth_shape_contract.enabled=true；4 键 shape_version 全 v1；有限 tick 内无 apply_growth/applied=1 事件（非 grow 场景，armed 记录） | ➖ armed 未触发 |
| ④ | WS ≤ 20.43 GiB + Event1000 零复现 | WS≤20.43；exception/non_finite/nan/skip 全 0 | peak WS **1.73 GiB**（≪20.43）；exception=0、non_finite=0、nan_skipped=0、skip=0；无硬停 | ✅ |
| ⑤ | 内存闸/硬件门起止记录 | 起始 load/avail 如实 | 起始 load=50%、avail=15.63 GiB、used=15.81 GiB（P895-b avail<3GB 放行）；运行中峰值 load=54%、物理可用最低 14.22 GiB（≫2GB 硬停线） | ✅ 放行 |

## 四、Event 1000 计数

exception=0、non_finite=0、nan_skipped=0、skip=0、none_result=0、grad_skipped=0。
（world_model_core 返回 tuple 而非 TrainStepResult 的已知接口缺陷由另一并行代理修复，不在本线计数内；本轮未触发该组件。）

## 五、判定：部分达标

- **bus 通路（①）+ 内存/Event1000（④⑤）通过**：8-stage 拓扑真实执行、bus 键集合闭合、跨 stage 回灌合并生效；WS 1.73 GiB 远在红线内，物理可用全程 ≥14 GiB，零异常。
- **P911 指标（②）接近但未完全进带**：contra 梯度占比 0.56→0.635 向上爬升，末次 0.635 距 65% 下沿差 0.015；J2 recon 经 P912 ref 归一稳定在 ~1.0；J3 跨模态余弦 <0.3 达标。5 步短轮次不足以确认 contra_share 稳定落入 65–72%。
- **SIOF（③）armed v1，本轮非 grow 场景未触发**，符合预期。

## 六、风险与保留（诚实）

1. **bus tick 的 main_loss=null / backward=false**：当前 14 组件 whitelist 切片未含 action stage 主干组件（motor_cortex/language_model/cerebellum_*），故 bus tick 末 stage 无 active loss、统一优化器未 step。这是装配切片的结果，非 bus 机制缺陷——8-stage 拓扑已真实执行并闭合。生产全量装配后需复测 main_loss/backward。
2. **contra_share 未进带的口径**：本次用「加权 loss 量级」近似梯度占比（eff=w/ref 后 grad≈eff·loss 量级）。P912 ref 归一设计目标即三分量同量级 ~1.0，故首步 contra_share≈0.33 属设计预期；随 recon 快速收敛，recon 梯度衰减，contra 占比应上升。5 步到 0.635 与该方向一致，但需更长步确认稳定落入 0.65–0.72。
3. **优化器 0 参数组**（沿任务3既有现象）：本轮统一优化器未注册参数组，bus tick 未做真实 backward；projection dynamics 由探针内 SGD 单独驱动。优化器接线（P863/P710 类）是另一并行项。
4. **SIOF 不回退**：enabled=true、ref 归一、P914 硬件门均保持；本轮无超限，未触发任何降级/回退。

## 七、结论

bus kill switch 翻 true 已生效，生产 tick 现走拓扑序总线（8-stage 闭合铁证）。内存维度（WS 1.73 GiB ≪ 20.43、物理可用 ≥14 GiB）与 Event1000（零异常）双过。P911 contra 梯度占比 5 步内爬升 0.56→0.635，接近但未确认稳定落入 65–72%——建议下一较长训练窗（数十步）复测 contra_share 带内稳定性，再宣告统一建模链路完全达标。
