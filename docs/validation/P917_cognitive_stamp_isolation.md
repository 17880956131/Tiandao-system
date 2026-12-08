# P917 认知钢印-分支隔离显式化（规则 Y 从判据落地为执行机制）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-30
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 性质：配置登记 + tmp 验证探针；**生产默认 enabled=false 零启用/零回归**；不回退 P915 A/B/C、规则 Y v4.0、SIOF、P914、unified_latent 0.945。
> 关联：P910_stamp_branch_isolation（S1-S6/detach 8 处登记）、规则 Y（v4.0）、P48-R2。

## 编号确认

- `scripts/allocate_p_number.py --next` → **917**；`docs/validation/P917*` 无存量。P917 可用。

## 阶段 ① 候选审计（规则 Y 三维判据：变更频率×错误代价×是否需泛化）

| 钢印候选 | kind | 训练态（静态核对） |
|---|---|---|
| S1 bus_topology_contract | 配置门（非张量 YAML） | 无参数，不可训练 |
| S2 p866_memory_gate | 代码硬门（monitor 线程） | 无参数，不可训练 |
| S3 p48r2_probe_gate | 配置门（on_probe_error=reject） | 无参数 |
| S4 standard_language_model | 冻结 nn.Module（P226/Qwen 容器） | **代码静态确认** `whole_brain_standard_lang_mixin.py:212-214` `.eval()`+全部参数 `requires_grad=False` |
| S5 whole_brain_data_buffer | detached 存储 | 无参数（存 detach.cpu） |
| S6 weight_safety_snapshot | detached 快照 | 无参数 |

景观区（可微）：unified_latent_projector（contra 梯度占比 0.945）、module_registry trainable、self_supervised（对比目标 stop-grad）。

## 阶段 ② 隔离机制落点（配置化，enabled=false 默认）

- 新配置：`configs/systems/governance/cognitive_stamp_isolation.yaml`
  - `enabled: false`（总开关，零启用）；`status: registered`
  - stamp_components 6 项（S4 标记 `enforce_requires_grad_false: true`）
  - landscape_components 3 项
  - detach_boundaries 6 组（既有 file:line 登记）
  - quality_gate: `on_probe_error: reject`（复用 P48-R2）
  - audit: changelog 指向 P917 文档、`unfreeze_requires_reason: true`
- **未改任何生产 .py**：配置不被生产加载时零行为变化；开关镜像 P915 Phase B/C registered/disabled 模式。

## 阶段 ③ 验证数值（tmp/p917_stamp_verify.py，不提交）

| 验收判据 | 实测 | 判定 |
|---|---|---|
| ③配置开关生效可测 | enabled=false、6 钢印条目、on_probe_error=reject 读出 | ✅ |
| ②隔离后逐值一致 max err<1e-8 | detach 等价 max_abs_err=**0.0** | ✅ |
| ④未钢印组件零回归 | unified_latent 28 参数梯度和=47.1（非零，不受影响）；peak WS 1.74 GiB | ✅ |
| ①钢印组件梯度恒 0（参数 no_grad） | **14 组件切片 S4 未实例化**（found=false，0 参数）→ grad=0 为空真；冻结静态确认于 212-214 行 | ⚠️**条件不足（运行时未直证）** |

**诚实三态（不粉饰）**：
- ①在生产 14 组件切片中，标准语言层（S4）未被装配（语言区未加载），探针枚举到 0 个钢印参数，"梯度恒 0"为空真，**不冒充为运行时证据**。
- S4 冻结的代码事实确凿（`whole_brain_standard_lang_mixin.py:212-214` `.eval()` + 遍历 `_p.requires_grad=False`）；运行时梯度恒 0 需在**全量语言装配**下复跑探针才能直证（候选，本线不强行启动全量装配）。
- 其余三项（开关/逐值一致/景观对照）实测达标。

## 回退方式

- `enabled: false` 即零启用；删除/停用本配置不影响任何生产路径（零 .py 改动）。
- git 回退锚点 = 本次 commit hash。

## 明确不启动（待用户拍板）

- P915 Phase D、P915 遗留三项、XPU 启用候选、空间音频三候选。
- S4 全量语言装配下的运行时梯度直证（需 heavier 装配）。

## 遗留

- S4 运行时 requires_grad=False + backward 后 grad=None 的运行时铁证待全量语言装配复跑（静态证据已登记）。
- 本配置 enabled=true 的生产接线（若未来启用）需走 P915 Phase D 式生产分派，本线不动。
