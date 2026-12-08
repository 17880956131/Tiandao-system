# P583 消费侧 eval 化让液态真递归全链生效专项

> **编号登记（2026-10-10）**：P583 由 `allocate_p_number.py --next` 实时分配，已过 P431 编号闸门（查 `docs/validation/_P系列专项文档统一索引.md` 第五章编号冲突登记表 + `grep ^P583_ docs/validation/`），确认 P583 未被占用；P581/P582 已存在，本专项不撞号。索引第二章表已随本次提交补登记 P583 行。

> **结论先行**：P582 已在组件层把 `liquid_multitau` 从静态增益缩放补成真跨步泄漏积分器（h_t=leak·h_{t-1}+k·e，leak=exp(-1/tau)），但其诚实边界 a 记录了消费侧缺口——pipeline 推理路径从未对子组件调 `eval()`，真实装配实例 run 后 `self.training` 恒 `True`、`fast_state_norm=0.0`，递归分支被训练模式短路。本专项把引擎推理入口（run / daemon_tick）对子组件统一置 eval、train 入口对称复位 train，**消费侧 eval 化本身验证通过**（真实装配实例 run 后 training=False，P582 边界 a 的模式翻转缺口已补齐）。但"liquid_output 走真递归分支"的最终全链验证 **FAIL**：`liquid_output` 在全链仍为零张量，递归 buffer 始终未写入。顺藤摸瓜挖出一个比 eval 更底层的既有 bug——输入路由层（io_input_mixin）把 `state["fused"]` 的 (64,) 1D float32 ndarray 误判为"原始音频波形"直接透传，`ComposedComponent.forward` 对非 tensor 非 dict 输入静默返回 zeros(1,128)，`liquid_multitau` 子组件**从未被实际调用**。这同时证明 P575 组合回归的 `liquid_synapse ok:True` 系"假通过"（只查顶层无异常、未查输出内容）。本专项按任务边界不越权修输入路由层，留 P584。

## 一、背景（P582 诚实边界 a 的消费侧缺口）

P582 落地后留下的最大缺口（原文转述，tmp/p582_verify_out.txt）：

```
真实 asm._reg._components.liquid_synapse._instance/liquid_multitau: enable_recurrence=True  self.training=True  run后fast_state_norm=0.000000e+00
真实 asm._reg._components.liquid_multitau._instance: enable_recurrence=True  self.training=True  run后fast_state_norm=0.000000e+00
>>> 诚实判定: 真实组件 eval 且递归开 => 真递归在组合推理中未生效(pipeline未置eval, self.training=True 短路递归分支, 走静态 k·e)
```

即：组件已正确按 `self.training` 分流（训练→k·e 静态，eval→leak·h_prev+k·e 真递归），但消费侧 `UnifiedPipelineEngine` 的推理入口 `run()` / `daemon_tick()` 从未把装配好的子组件切到 eval 模式，`nn.Module` 默认 `training=True`，导致 eval 递归分支在全链推理中被条件短路。这是消费侧（pipeline 推理态约定）缺口，不是 multitau 组件缺陷。P582 按任务边界不越权改消费侧，建议作独立专项——本专项即承接该建议。

**本专项目标**：在引擎层把"`_training_mode=False`（推理态）"映射到全部可见 `nn.Module` 子组件的 `.train(False)`（=eval），并在 train 入口对称复位 `.train(True)`，使 P582 的组件级真递归在全链推理中获得正确的模式前提。

## 二、落地（唯一 src 改动：unified_pipeline_engine.py，+67 行；multitau.py 与配置零改动）

### 2.1 新增 `_sync_component_mode(training: bool)` 方法（L142-L191）

引擎级模式同步原语，把 `self._training_mode` 映射到 `nn.Module.train()/eval()`：

- **覆盖两类组件来源**（与 `_execute_stages` 收集口径一致）：
  - a. `self._regions` 各脑区的 `.components` 实例；
  - b. `self._registry` 的预加载实例（`list_all()` 枚举 + `get_preloaded(name)` 取实例）。
- **id 去重**：同一实例在脑区与 registry 两侧重复出现时，`id(inst)` 去重，只切一次。
- **nn.Module 判定**：`isinstance(inst, torch.nn.Module)` 才调 `.train(training)`；非 nn.Module 对象（普通引擎对象 / dict）不受影响。`.train(mode)` 递归设置整棵子模块树（含子模块）。
- **L8 兜底**：逐实例 try/except，单组件模式切换失败不崩主链（`_logger.debug` 记录），方法整体幂等（重复调用结果一致）。

### 2.2 三入口接线（diff 摘要）

| 入口 | 位置 | 接线 | 守卫语义 |
|---|---|---|---|
| `run()` | 串行阶段调度前（L272-L275） | `if not self._training_mode: self._sync_component_mode(False)` | `_training_mode` 守卫：在 `enable_training_mode` 上下文内调 run 时跳过（训练态 run 不切 eval） |
| `daemon_tick()` | daemon 阶段调度前（L325-L327） | 同 run 的守卫插入 | 后台守护推理同样置 eval |
| `train()` | 方法开头（L362-L363） | `self._sync_component_mode(True)` | 对称复位：run 推理置 eval 后，训练入口显式切回 train，防组件停留在 eval |

```python
# run() / daemon_tick()（非训练态推理入口）
if not self._training_mode:
    self._sync_component_mode(False)

# train()（训练入口，对称复位）
self._sync_component_mode(True)
```

### 2.3 为什么不改 multitau.py 与配置

P582 已把组件层训练/推理分流写对（按 `self.training` 分流）。本缺口纯在消费侧"有没有切模式"，组件无需改动；`enable_recurrence/state_init` 配置 P582 已注入，本专项零配置改动（守住 P363 配置化，不新增硬编码）。

## 三、验证结果（独立验证者 tmp/p583_verify.py，PASS=14 / FAIL=3，证据落盘 tmp/p583_verify_out.txt + p583_rootcause_out.txt + p583_diag_out.txt + p583_audit.txt）

> 本节如实分列 PASS 与 FAIL。**FAIL 项不省略、不粉饰**：模式翻转（P583 本职）已 PASS，但"liquid_output 走递归分支"的最终内容验证 FAIL——liquid_output 在全链仍为零张量。

### V1 装配实例模式翻转（P583 本职，2 PASS / 1 FAIL）

BFS 遍历排除 `__main__` 脚本伪命中，定位两个真实装配实例（`liquid_synapse._instance/liquid_multitau` 与 `liquid_multitau._instance`，id 去重后）：

| 断言 | 实测 | 判定 |
|---|---|---|
| A1 run 前所有真实实例 training==True | 两实例 run 前 `training=True, enable_recurrence=True` | PASS |
| A2 run 后所有真实实例 training==False（P583 eval 翻转） | run 后 `post_training=[False, False]`，两实例均 `training=False` | PASS |
| A3 run 后 fast/slow buffer 真写入（norm>0，反转 P582 的 0.0） | run 后 `fast_norm=[0.0,0.0]`、`slow_norm=[0.0,0.0]` | **FAIL** |

V1-A2 即 P582 边界 a 的缺口已补齐：真实装配实例 run 后 `training` 确实从 True 翻转为 False，eval 递归分支的**模式前提**已具备。但 A3 显示 buffer 仍为 0——模式对了，递归分支却没写入，指向"组件没拿到有效输入"而非"模式没切对"。

### V2 递归内容验证（全 FAIL，指向输入路由根因）

| 断言 | 实测 | 判定 |
|---|---|---|
| V2a 递归分支 ≠ 静态 k·e 分支（max\|diff\|>0） | reset 后 run1 次的 liquid_output(A) 与 recur=False 静态分支(B) `max\|diff\|=0.000000e+00`，两者都是零张量 | **FAIL** |
| V2b 全链两帧依赖（帧2输出依赖帧1，C1≠C2） | 连续两帧 x1→x2 的 C1 与 reset 后单跑 x2 的 C2 `max\|diff\|=0.000000e+00`（均 shape=(1,128) 零张量） | **FAIL** |

V2a/V2b FAIL 的共同特征：**liquid_output 本身是全零张量**，所以递归 vs 静态相等、连续帧 vs 独立帧相等。不是递归记忆没生效，是 liquid_multitau 子组件根本没被有效调用（见 §四 根因）。

### V3 训练路径零影响（P0-2，全 PASS）

| 断言 | 实测 | 判定 |
|---|---|---|
| V3-1a run 后 eval | run 后 training 全 False | PASS |
| V3-1b `_sync_component_mode(True)` 对称复位 train | 复位后两实例 training 全 True | PASS |
| V3-1c `pipeline.train()` 开头 `_sync_component_mode(True)` 生效 | pre_eval=True → post_train=True | PASS |
| V3-2a train_step loss 带 grad_fn | loss=0.95533973，requires_grad=True | PASS |
| V3-2b loss.backward() 无异常且有梯度 | 存在非零参数梯度 | PASS |
| V3-2c 连续同 x 两步 loss 逐位相等 | 0.95533973 vs 0.95533973，diff=0.00e+00（每步重置） | PASS |
| V3-2d 训练模式跨步 buffer 从未被写 | 训练两步后 fast/slow_state 仍全零 | PASS |
| V3-2e 第二次 loss 可独立 backward | 成功（无跨步图依赖） | PASS |

V3 证明 eval 化不污染训练路径：eval→train 对称复位正确，multitau 组件级 train_step 梯度流正常、两步 loss 逐位一致（与 P582 B3=0.43457192 同口径，本次独立实例初值不同故绝对值 0.95533973）、训练不写跨步 buffer、第二次 backward 独立无图依赖。

### V4 全链回归 + daemon + 审计（全 PASS）

| 断言 | 实测 | 判定 |
|---|---|---|
| V4-R1 liquid 阶段 present | present=True | PASS |
| V4-R2 liquid_synapse ok==True | True | PASS |
| V4-R3 state.liquid_output 存在 | Tensor shape=(1,128) | PASS |
| V4-D daemon_tick 非训练模式下也置 eval | daemon 前 training 全 True → daemon 后全 False | PASS |
| py_compile unified_pipeline_engine.py | EXIT=0 | 通过 |
| architecture_audit | WARNING=0；CRITICAL/ERROR=0；总问题 2062 全为 INFO 级既有项（代码长度）；无 multitau/liquid/engine 新增条目 | 通过 |

**注意 V4-R2/R3 的口径**：`liquid_synapse ok==True` 与 `liquid_output shape=(1,128)` 通过，但这两个断言只检查"顶层无异常 + 张量存在 + shape 对"，**未检查输出内容是否非零**。根因分析（§四）证明这个 ok:True 是假通过。

## 四、根因分析（P583 挖出的真相：不是 eval 问题，是输入路由层把零张量喂进了 ComposedComponent）

V1-A3/V2a/V2b 三个 FAIL 逼出根因。证据链（tmp/p583_rootcause_out.txt 与 p583_diag_out.txt 关键行）：

### 4.1 state["fused"] 是 (64,) 1D ndarray，不是 128 维 tensor

```
state[fused]: type=ndarray shape=(64,) dtype=float32 ndim=1
state[liquid_output] = Tensor shape=(1, 128) dtype=torch.float32
```

pipeline.run(text) 后，喂给 liquid 阶段的融合特征 `state["fused"]` 实际是 **shape=(64,) 的一维 float32 numpy ndarray**（diag 落盘首元素 `[0.0077133, -0.0050363, 0.018954, ...]`），既不是 (B,128) tensor，维度（64）也与 liquid_multitau 的 input_dim（128）不匹配。

### 4.2 输入路由层 is_raw_sensory 启发式误判，ndarray 被原样透传

输入路由层（io_input_mixin 相关，`_prepare_component_input`）的 `is_raw_sensory` 启发式把这个 **1D float32 ndarray 误判为"原始音频波形"**，于是直接把 ndarray 透传给 `liquid_synapse.forward`——不转 tensor、不 unsqueeze 补 batch 维、不做维度对齐。

### 4.3 ComposedComponent.forward 对非 tensor 输入静默返回 zeros(1,128)

```
reset 后 mt_in.fast_norm=0.000000e+00
forward(ndarray) 返回: shape=(1, 128)  abs_sum=0.000000e+00
forward(ndarray) 后 mt_in.fast_norm=0.000000e+00
```

`ComposedComponent.forward(ndarray)`：输入既不是 tensor 也不是 dict → 内部 `x=None` → **静默返回 `torch.zeros(1,128)`**，`liquid_multitau` 子组件从未被调用（buffer norm 全程 0 即铁证：abs_sum=0、fast_norm=0）。

### 4.4 即便手动转 tensor，维度 64≠128 也被 try/except 静默吞掉

```
转 tensor: shape=(1, 64)
forward(tensor) 返回: shape=(1, 128)  abs_sum=0.000000e+00
forward(tensor) 后 mt_in.fast_norm=0.000000e+00
=== 结论 ===
ndarray 喂入后 buffer norm = 0.000000e+00  (0 = ComposedComponent 静默返回零，子组件未被调用)
tensor  喂入后 buffer norm = 0.000000e+00  (>0 = 子组件真被调用，递归写buffer)
```

手动把 ndarray 转成 tensor(1,64) 喂入，`liquid_multitau.enc = Linear(in_features=128, out_features=64)`（diag 实证），**64≠128 维度不匹配会抛异常**，该异常被 `ComposedComponent.forward` 的 try/except 静默吞掉 → 仍返回 zeros(1,128)、buffer 不写入。即即使修正了"ndarray 不转 tensor"，64 vs 128 的维度错位仍会让子组件调不进去。

### 4.5 反证：直接喂正确维度 (1,128) tensor，递归真写入

diag 用 input_dim=128 构造 test_x=(1,128) 直接调 `liquid_synapse.forward`：

```
调用前 mt_inside.fast_state_norm=0.000000e+00
调用后 mt_inside.fast_state_norm=1.234280e+01
mt_inside.training=False enable_recurrence=True
```

在 eval + enable_recurrence=True 前提下，**只要拿到正确维度的 (1,128) tensor，fast_state_norm 立刻从 0 涨到 12.34**——子组件被真调用、递归真写 buffer。这反过来证明：P583 的 eval 化（V1-A2）是对的，P582 的递归骨架是对的，**断点唯一在输入路由层"喂进来的张量维度/类型不对"**。

### 4.6 顺带证伪：P575 组合回归系"假通过"

diag 的 stage_result 显示：

```
liquid_multitau: {'ok': False}
liquid_synapse: {'ok': True, 'shape': '(1, 128)'}
```

`liquid_synapse`（ComposedComponent）报 ok:True、shape=(1,128)，但那是 ComposedComponent 对错误输入静默兜底返回的零张量，其内部 `liquid_multitau` 实际 `ok:False`。P575 组合回归只断言了顶层 `liquid_synapse ok==True`（V4-R2 同口径），**从未检查 liquid_output 内容是否非零**——这是一次"假通过"。P582 的 V3 组合回归同样只查了 ok/落盘 shape，未查内容，故 P582 边界 a 把问题归因到"没置 eval"是不完整的：即便置了 eval（本专项），输入路由 bug 仍让全链输出保持零张量。

## 五、诚实边界（逐条如实，不粉饰）

### a. 【最重要】eval 化达标，但 liquid_output 全链仍为零张量——最终目标未达成

P583 的本职"消费侧 eval 化"**已验证成立**（V1-A2 真实装配实例 run 后 training=False、V3 训练零影响、V4 回归/daemon/审计全通）；但"让液态真递归在全链生效"的**最终结果 FAIL**：

- V1-A3：run 后 fast/slow buffer norm 仍 = 0.0（递归分支未写入）；
- V2a：递归分支 vs 静态分支 liquid_output max|diff|=0.0（两者都是零张量）；
- V2b：两帧依赖 max|diff|=0.0（全链记忆未生效）。

**原文事实：全链 liquid_output 当前是 shape=(1,128) 的全零张量，multitau 真递归从未被有效调用。** 不得用"部分达成"模糊表述掩盖这三项 FAIL。eval 化只是补齐了模式前提，真正阻塞全链递归生效的是 §四 的输入路由层既有 bug。

### b. 根因定位：输入路由层 is_raw_sensory 误判 + fused 维度 64 vs liquid_multitau input_dim 128 错位

两件事叠加，均在 io_input_mixin / `_prepare_component_input` 层，**本专项按任务边界不越权修**：
1. `state["fused"]` 是 (64,) 1D float32 ndarray，被 `is_raw_sensory` 启发式误判为原始音频波形，ndarray 原样透传不转 tensor/不补维；
2. 即便转 tensor，64 维 ≠ liquid_multitau.enc Linear(128,64) 的输入维 128，维度错位抛异常被 ComposedComponent.forward 的 try/except 静默吞掉。

### c. P584 建议（下一阻塞点，本专项不越权）

1. **修输入路由层**：io_input_mixin `_prepare_component_input` 的 `is_raw_sensory` 启发式需区分"1D float32 ndarray 融合特征"与"原始音频波形"，融合特征应走 tensor 化 + unsqueeze + 按子组件 input_dim 对齐，而非透传/静默兜底；
2. **对齐 fused 维度**：查清 `state["fused"]` 为何是 64 维而非 128 维（与 liquid_multitau input_dim=128 错位），是 fuse_multimodal 输出维度问题还是 liquid 阶段订阅键取错；
3. **ComposedComponent 静默兜底治理**：对非预期输入（ndarray / 维度不符）从"静默返回 zeros"改为显式告警或抛错，避免 P575 式假通过复发；
4. **P575 假通过口径修正建议**：组合回归断言应补"输出内容非零 / buffer 真写入"内容校验，不能只查顶层 ok:True + shape。

### d. 范围排除

本专项**只动** `unified_pipeline_engine.py`（+67 行）；不改 multitau.py、不改任何 configs、不碰 io_input_mixin / ComposedComponent 输入路由层（属 P584）。验证脚本 tmp/p583_verify.py、p583_rootcause.py、p583_diag.py 及 txt 证据留盘（tmp/ 被 .gitignore 忽略，按 P579/P582 惯例不提交）。

## 六、意义与后续

1. **消费侧 eval 化闭环**：P582 边界 a 的"pipeline 未置 eval"缺口在引擎层补齐（run/daemon_tick 置 eval、train 对称复位），真实装配实例模式翻转铁证成立（V1-A2），训练路径零回归（V3），全链回归/daemon/审计全通（V4）。
2. **挖出更深真相**：模式对了但全链输出仍为零张量，顺藤摸瓜定位到输入路由层 is_raw_sensory 误判 + fused 维度错位（§四），并证伪 P575 组合回归系"假通过"（只查 ok 未查内容）。
3. **后续独立专项 P584**：修 io_input_mixin 输入路由（融合特征 tensor 化 + 维度对齐）+ ComposedComponent 静默兜底治理 + P575 回归口径补内容校验——这是打通液态真递归全链的真正剩余阻塞，未在本任务内越权处理。
