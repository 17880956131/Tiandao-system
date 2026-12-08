> **状态**：已完成
> **侧别**：模型侧
> **类型**：任务记录

# P213 LTC液态神经元种群 n_neurons 纳入SIOF可增长位点专项

## 一、起因

用户提出：LTC 神经元种群的 `n_neurons` 尚未纳入 SIOF（自我递增优化框架）可增长位点。该任务涉及两块：

1. **SIOF 可增长位点扩展**：让 `n_neurons` 成为结构型可增长参数
2. **神经元种群 numpy → torch 重构**：原实现是纯 numpy 列表循环，无法支持动态参数扩展与梯度训练

## 二、现状盘点（修改前）

| 项目 | 修改前状态 |
|------|-----------|
| SIOF 结构参数白名单 | `_STRUCT_PARAM_KEYS` 含 `num_neurons`；`_STRUCT_KEY_PATTERNS` 含 `re.compile(r"neurons?$")` 可匹配 `n_neurons` |
| LTC 组件注册 | ❌ 未注册到 `configs/brain_trainable_components.yaml`，SIOF 完全不知道它存在 |
| LTC 实现 | 纯 numpy：`LiquidNeuronPopulationNeuronL4` 内部是 n_neurons 个 `LiquidTimeConstantNeuronNeuronL4` 对象列表循环 |
| 动态扩展能力 | ❌ 无——n_neurons 是构造时固定值，无法增长 |

## 三、实现内容

### 3.1 YAML 组件注册（SIOF 可增长位点）

`configs/brain_trainable_components.yaml` 末尾新增：

```yaml
liquid_neuron_population:
  brain_region: neuron_foundation
  class_path: common.L4_0_engines.research.liquid.neuron
  class_name: LiquidNeuronPopulationTorch
  kwargs:
    n_neurons: 64
    n_input: 32
    tau_base: 20.0
    inh_strength: -0.2
  enabled: true
```

SIOF `build_component_specs()` 自动识别 `n_neurons` 为结构参数（经 `neurons?$` 模式匹配），生成可增长规格：**min=32, max=128, step=8, current=64**。

### 3.2 Torch 版重构（向量化 + 可训练）

`src/common/L4_0_engines/research/liquid/neuron.py`（203 行 → 439 行）新增 `LiquidNeuronPopulationTorch`（torch `nn.Module`）：

- **向量化**：`n_neurons` 作为第一维，替代 n_neurons 个独立对象列表循环
- **权重矩阵**（全部 `nn.Parameter` 可训练）：
  - `W_in [n_neurons, n_input]`：输入权重
  - `W_rec [n_neurons]`：自连接权重（对角化）
  - `W_tau [n_neurons, n_input+1]`：τ 控制器
  - `b_tau [n_neurons]`：τ 偏置（初始化 = tau_base）
  - `b [n_neurons]`：激活偏置
- **隐状态**：`register_buffer`（`_h`/`_r`），不参与梯度、随模型移动设备
- **数学等价**：动态 τ（softplus）、门控 g、RK2 ODE、赢者通吃侧抑制，与 numpy 版完全一致
- **L8 降级**：torch 导入失败时 numpy 版仍可用（文件顶部 try/except 包裹）

### 3.3 动态增长方法 `grow_neurons(new_n)`

SIOF 增长应用接口（供下游装配层在 SIOF 接受新配置后调用）：

- 扩展全部权重矩阵第 0 维：`[old_n, ...] → [new_n, ...]`
- **旧神经元参数逐元素保留**（`torch.cat` 保留旧数据）
- 新神经元按原初始化规则生成（`b_tau=tau_base`、W 按 scale 随机初始化）
- 只增不减（`new_n <= old_n` 时跳过并记录状态）
- 返回 `{old_n, new_n, added, status}`

## 四、验证结果

### 4.1 单元级验证（4 项全过）

| 测试项 | 结果 |
|--------|------|
| SIOF 识别 n_neurons | ✅ min=32/max=128/step=8/current=64 |
| 前向传播形状 | ✅ spikes/membrane/taus 均 [n_neurons] |
| 批量时序处理 | ✅ [T, n_neurons] |
| 增长扩展 64→128 | ✅ 旧参数保留 + 新参数初始化正确 |
| 梯度可训练 | ✅ 全部 5 组参数有梯度 |

### 4.2 端到端验证（4 项全过）

| 验证项 | 结果 | 关键数据 |
|--------|------|----------|
| numpy ↔ torch 数学一致性 | ✅ 完全一致 | membrane/tau 最大误差 **0.000000** |
| SIOF 实际增长步 | ✅ 已接入 | `maybe_step()` 执行一代，**accepted=1**，51 区规格参与 |
| 训练 loss 下降 | ✅ 可端到端训练 | 初始 0.0065 → 最终 -0.8332，100 步持续下降 |
| 增长→继续训练连贯性 | ✅ SIOF 核心场景闭环 | 16→32 增长，旧知识保留，增长后继续训练正常 |

### 4.3 规范检查

| 检查项 | 结果 |
|--------|------|
| 架构审查工具（P145） | ✅ neuron.py 无新增问题（存量 2989 均为历史遗留） |
| 单文件 ≤1000 行 | ✅ 439 行 |
| 单行 ≤100 字符 | ✅ 0 超长行 |
| 独立模块/训练器/验证脚本 | ✅ 无——通过 yaml 注册 + nn.Module 接入，非独立训练器 |

## 五、链路说明

```
SIOF 进化搜索（growth_orchestrator）
  └─ 搜索 n_neurons 新值（已验证 accepted=1）
      └─ 组件增长应用（grow_neurons(new_n)）
          ├─ 旧神经元参数保留
          └─ 新神经元按原规则初始化
              └─ 增长后继续训练（优化器需重建，因参数形状变化）
```

**职责划分**：
- SIOF（`SelfIncrementalOrchestrator`）：进化搜索 → 找到结构参数合法新值 → fitness 评估接受
- 组件（`LiquidNeuronPopulationTorch.grow_neurons`）：提供实际增长应用能力
- 下游装配层（如 WholeBrainTrainingEngine）：在 SIOF 接受后调用 `grow_neurons` 完成实际增长

## 六、遗留事项

1. **优化器重建**：`grow_neurons` 改变参数形状后，外部优化器需重建（torch 优化器不感知参数形状变化）
2. **下游装配层接入**：SIOF 接受新配置后，由哪个装配环节调用 `grow_neurons` 尚未接线（本次任务只完成组件侧能力 + SIOF 识别，不越界改训练引擎）
3. **numpy 版保留**：`LiquidNeuronPopulationNeuronL4` 保留为 L8 降级，未被删除

## 七、变更文件清单

| 文件 | 变更 |
|------|------|
| `configs/brain_trainable_components.yaml` | +1 组件注册（liquid_neuron_population） |
| `src/common/L4_0_engines/research/liquid/neuron.py` | 203→439 行（+torch 导入 L8 降级 + LiquidNeuronPopulationTorch 类） |

## 八、结论

LTC 神经元种群 `n_neurons` 已真正纳入 SIOF 可增长位点：SIOF 能识别并搜索该参数，组件提供正确的增长应用能力，且 torch 版与 numpy 版数学完全等价（误差 0）、可端到端训练。任务完成。

---

## 附录 A：P213-R1/R2 增长应用闭环与优化器重建（2026-09-10 补录）

### A.1 起因

§六 遗留事项 1（优化器重建）和 2（下游装配层接入）已执行，SIOF 完成"搜索→应用"闭环。

### A.2 实现内容

**`src/common/L4_0_engines/evolution/growth_runtime.py`（288→387 行）：**

| 新增 | 说明 |
|------|------|
| `apply_growth(accepted_details)` | 核心增长应用器：对 SIOF 接受的 region，复用组件实例（缓存保权重）→ 解析 `grow_<key>` 方法（`n_neurons`→`grow_neurons`，剥离 `n_`/`num_` 前缀）→ 调用增长 → 触发钩子 |
| `register_growth_hook(region_id, hook)` | 增长应用后回调 `hook(instance, config)`——装配方可借此重建优化器 |
| `_get_or_create_component(region_id)` | 组件实例缓存：首次按 yaml 元信息实例化，之后复用（保证增长建立在已训练权重之上，不丢知识） |
| `_load_component_meta(region_id)` | 从 brain_trainable_components.yaml 读取 class_path/class_name/kwargs |
| `maybe_step()` 改造 | accepted 时保留 `accepted_details: {region_id: config}`，并自动调用 `apply_growth()`（SIOF 内部闭环） |
| `get_activation_report()` | 增加 `growth_apply_stats` 输出 |

**`src/common/L4_0_engines/research/liquid/neuron.py`（439→448 行）：**

| 新增 | 说明 |
|------|------|
| `_param_version` | 参数版本号：`grow_neurons` 成功后自增，作为结构变化信号 |
| `get_param_version()` | 供外部检测结构变化并重建优化器 |

**根因修复（重要）：**

- `growth_runtime._ROOT` 原为 `[".."] * 5`（多一层），计算出 `C:\Users\17880\Desktop` 而非项目根——导致 `_load_config()` 永远读不到 `unified_training.yaml`，**SIOF 在实际训练中 enabled 恒为 False，从未真正按配置启用**。修正为 `[".."] * 4`。
- 修正后确认：`unified_training.yaml` 的 `self_incremental` 段（enabled: False 默认关）现可被正确加载，配置驱动链路打通。

### A.3 验证结果

| 验证项 | 结果 |
|--------|------|
| apply_growth 驱动 LTC 增长 | ✅ applied=1，n_neurons 64→96 |
| 组件实例缓存复用 | ✅ 二次调用复用同一实例（权重不丢） |
| 增长钩子触发 | ✅ hook(instance, config) 调用，param_version=1 |
| 增长后权重保留 | ✅ 旧 64 神经元 W_in 逐元素匹配 |
| 参数版本自增 | ✅ grow 后 version +1（优化器重建检测信号） |
| maybe_step 全闭环 | ✅ accepted → apply_growth 自动执行（accepted 了 language/modular_attention 区） |
| 无 grow 方法组件 | ✅ 优雅跳过（skipped），不崩溃 |
| 架构审查 | ✅ growth_runtime/neuron 无新增问题 |
| 代码规范 | ✅ 387/448 行均 ≤1000，无超 100 字符行 |

### A.4 遗留（更新后）

1. **REGISTRY 9 区组件无 grow 方法**：~~`language`/`modular_attention` 等硬件区被 SIOF 接受后无实例/grow 方法（记为 skipped）~~ → **[P213-R3/R4 + P222/P216/P217 已解决 2026-09-10]**
   - `growth_runtime.py` 新增 `REGION_COMPONENT_MAP`（9 区 → yaml 组件）+ `PARAM_SYNONYMS`（参数名同义词归一化），规格区实例可定位
   - **9/9 区 grow 能力全覆盖**：
     - `language`(grow_n_layers) / `vision`(grow_hidden_size) / `hidden_processing`(grow_output_dim) / `auditory`(grow_output_dim) / `global_state`(grow_subspace_dim) / `gating`(grow_d_model) — 均已实测应用成功
     - `world_model`(grow_latent_dim / grow_hidden_dim，P222) — 已实测：JEPA encoder/dynamics 全重建+权重迁移
     - `consciousness`(grow_dim / grow_hidden_dim，P217) — 已实测：量子空间维度精确扩展，hidden_dim 载体为 dim
     - `wave_evolver`(grow_dim，P216) — 规格参数（conv 系列）在 hilbert 组件无对应结构，grow_channels/grow_conv_layers/grow_num_layers 返回**诚实 noop**（不计 changed、不误报增长）
2. **numpy 版保留**：`LiquidNeuronPopulationNeuronL4` 保留为 L8 降级。

> **P213-R3 区域专项文档**：P214(language) / P215(global_state) / P216(wave_evolver) / P217(consciousness) / P218(hidden_processing) / P219(gating) / P220(vision) / P221(auditory) / P222(world_model)
