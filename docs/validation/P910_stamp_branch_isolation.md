# 钢印-分支隔离机制登记（显式化现有隔离行为，零语义变化）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-30
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 性质：**纯文档登记，零生产代码改动**；逐项静态核对现有隔离行为并显式化；不回退任何已生效机制。
> 关联：P910 bus 契约、P866 规则 W、P48-R2、P226/P487 标准层、P911 unified_latent。

## 一、设计语义

- **钢印区（stamp）**：确定性、硬冻结、非可微的机制层——其输出/状态不进入梯度计算图，变更需走审计流程（git 回退锚 + 规则 U 溯源）。
- **景观区（landscape）**：可微学习组件——train_step 返回带 grad_fn 的 loss，参数汇入统一优化器。
- **隔离纪律**：景观区输出进入钢印区前必须 detach（断梯度图）；钢印区参数 requires_grad=False。

## 二、钢印清单（逐项：机制 / 位置 / 冻结确认）

| # | 钢印机制 | 位置（文件:行） | 冻结/非可微确认 |
|---|---|---|---|
| S1 | 信息总线契约 bus_topology | `configs/.../bus_topology.yaml`（P910） | YAML 配置，**非张量**，代码硬读取，无梯度 |
| S2 | 内存门/规则 W | whole_brain monitor 线程（WS_STOP=18.0 / AVAIL_STOP=2.0） | **非张量代码硬门**，线程 set() 停训练，无梯度 |
| S3 | P48-R2 退化闸门 | `weight_hot_switch.py:168` | `qg_on_probe_error = qg.get("on_probe_error","reject")`——**默认 reject**；291 行 allow 分支 |
| S4 | P226/P487 标准语言层（Qwen 第三方权重容器） | `whole_brain_standard_lang_mixin.py:212-214`（301 同） | `.eval()` + 全部参数 `_p.requires_grad=False`——**真钢印，硬冻结** |
| S5 | 数据缓冲区 | `whole_brain_data_buffer.py:95` | 存 `v.detach().cpu()`——写回前断图 |
| S6 | 权重安全快照 | `weight_safety_mixin.py:88` | `{k: v.detach().cpu().clone()}`——快照断图 |

## 三、景观区清单（可微）

| # | 景观组件 | 说明 |
|---|---|---|
| L1 | unified_latent_projector（P911） | contrastive/recon/matrix 复合 loss，带 grad_fn；梯度占比 contra≈0.945（1332f24 落定） |
| L2 | module_registry 注册的 trainable_components | train_step 返回 TrainStepResult(loss 带 grad_fn)，入统一优化器 |
| L3 | self_supervised_component | 可微，但对比目标 `z_t1_target.detach()`（stop-gradient，185/188/207） |

## 四、detach 边界登记（现有边界，逐项 file:line）

> **结论：景观→钢印的 detach 边界已全部存在，无需补代码。**

| 边界 | 位置 | detach 行为 |
|---|---|---|
| 缓冲区写回 | `brain_buffer_mixin.py:77` | `v.detach().cpu()` |
| 数据缓冲处理 | `whole_brain_data_buffer.py:95` | `processed[k]=v.detach().cpu()` |
| bus batch 写回 | `whole_brain_component_mixin.py:1113` / `1138` | `_feat.detach()` / `hidden.detach()` |
| 语言隐藏写回 | `whole_brain_language_mixin.py:377` | `last_hidden=hidden[:,-1,:].detach()` |
| ref_container 压缩 | `compression_hook.py:108` | ref state_dict `v.detach().cpu().clone()` |
| 对比目标 stop-grad | `whole_brain_self_supervised_mixin.py:185/188/207` | `z_t1_target.detach()` |
| 标准层状态落盘 | `whole_brain_standard_lang_mixin.py:393/396/549` | state_dict `v.detach().to(bfloat16)` |
| 动作/好奇写回控制面 | `whole_brain_component_mixin.py:651/655/706` | state/action/curiosity `.detach().cpu()` |

**缺 detach 边界项**：静态核对未发现景观输出无 detach 直入钢印区的缺口（统一优化器聚合处只取可微组件 loss.backward()，钢印组件非张量不进图）。**0 项需补。**

## 五、分支输出校验闸门登记

- 复用 P48-R2：`weight_hot_switch.py:168` `on_probe_error` 默认 **reject**——分支（景观区）产出的权重/探针结果进入钢印区（热切换生效）前，探针校验失败即拒绝应用（line 291 allow 为显式放行分支）。
- 登记为**分支→钢印入口的统一闸门**：景观区任何产出欲固化为钢印状态（权重热切换/检查点生效），必经 probe 校验，reject 则不落地。

## 六、钢印区变更审计流程（登记）

1. 钢印机制（S1–S6）变更须走 `PROJECT_RULES.md` 真源修改 + `python scripts/check_rule_sync.py --fix` 同步。
2. commit message 含钢印区标识（如"钢印区：XXX"），git commit hash 作为**回退锚点**。
3. 规则 U 溯源：文档须作者/日期/模型版本/AI 标识（禁止"项目文档"无主体署名）。
4. 标准层（S4）解冻须显式 `requires_grad=True` 并登记理由（P518/P554 参数扩散链），禁止默默解冻。

## 七、回归验证（零行为变化）

- 本任务为纯文档登记，**未改任何 .py 代码**。
- 静态核对：detach 边界（§四 8 处）与冻结层（§二 S4 requires_grad=False）均为既有代码，本次仅显式化登记。
- 既有长窗实测（8257aed4）：backward 40/40、Event1000 全 0、peak WS 1.73——隔离边界不影响训练图，0 行为变化。

## 八、判定与遗留

- **判定：达标（显式化完成）**——钢印区 6 项、景观区 3 项、detach 边界 8 处、校验闸门 1 处逐项登记；缺 detach 边界 0 项。
- 遗留：本登记为静态核对，未做运行时 requires_grad 全量枚举脚本（探针可选）；如需运行时铁证可补 tmp 探针枚举 S4 参数 requires_grad。
