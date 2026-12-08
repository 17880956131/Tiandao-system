# P879-3 tick 训练步归因打点专项（loss 分量 / batch 来源 / 更新统计）

> 生成日期：2026-10-23 | 作者：天道系统 AI 治理线（训练可观测子线 T3）| 工具来源：本地代码/主日志 `logs/tiandao.log` 实查 + tmp 只读探针 | AI 代理标识：Doubao 代理执行（模型版本不可见，不编造）
> 关联：P874（编排器真训练接入）、P875（编排器装配断点修复）、P464（tick 诊断盲区首埋点）、P875-6（loss 组合闸门）、P145（禁独立模块/训练器/验证脚本）、P866（内存红线）

## 一、根因：为什么 tick 日志的 loss 缺少归因信息

主日志实锤（PID 86168，`logs/tiandao.log`）：

```
2026-10-23 19:32:13 [INFO] [PID:86168] ServeTrainCoordinator: 训练-服务协调器: tick 训练步完成 loss=18.00 (累计训练步=342, mode=orchestrator_real)
```

单行只有 **total loss + 累计步数 + mode**，缺三样归因信息，导致 71-74 平台期（历史取证 step160/180/200 权重 max|Δ|=0 全零更新）无法定位是"哪个分量不降"、"数据从哪来"、"参数到底有没有被更新"。根因分四环，全部为代码实查：

1. **协调器日志行只取 `result["total"]`，分量字段在传递中被丢弃**
   `serve_train_coordinator.py` 原 L466 日志只格式化 `result.get("total")`。编排器结果经 `serve_train_coordinator_orchestrator_mixin._train_via_orchestrator`（L213-221）回流时，只挑了 `total/total_loss/lm_loss/mode/best_loss/gate_rejects/brain_components_trained` 七个键；编排器原生返回 dict 里的 `consciousness_loss / aux_loss / ewc_loss / aux_details / brain_component_losses`（orchestrator.py L745-773）**一律未转发**，协调器侧拿不到。

2. **LM 标量本身就是死字段（`lm_loss_val` 从未被赋值）**
   `UnifiedTrainingOrchestrator.train_step` 的 ctx 初始化 `"lm_loss_val": 0.0`（orchestrator.py L531），但全函数没有任何一处 `ctx["lm_loss_val"] = ...` 赋值——`unified_forward` 产出的 `outputs["lm_loss"]` 张量（L420）只用于组合 `total_loss`，其标量值从未写回 ctx；最终 `result["lm_loss"] = ctx.get("lm_loss_val", 0.0)`（L748）**恒为 0.0**。即：即便日志打印 lm_loss 也是假 0，故本专项如实标 `lm=n/a(未透传)`，不打印死值冒充。

3. **batch 来源与样本计数从未进入日志**
   `_build_training_batch()`（L652-717）三条来源（数据集批 `dataset_real` / 感知批 `perception_stream` / 真实语料批）只有前两者在 batch dict 里盖了 `_source` 戳（dataset mixin L199、主类 L767），**语料路径 `_adapt_real_batch`（L788-796）不盖 `_source`**；且这些字段在 tick 日志处从未被读取，日志行也没有样本数（B）。

4. **更新统计无任何出口**
   编排器 `_backward_and_step`（orchestrator.py L682-689）执行 `backward → clip_grad_norm_（返回值被丢弃）→ optimizer.step()`，但**不回传有梯度参数数、不回传梯度范数、不统计实际更新参数**；协调器日志同样无此三项。平台期"全零更新"因此只能靠事后比对权重 max|Δ|，运行时零信号。

**一句话**：不是 loss 算错，而是**归因信息在"编排器原生返回 → mixin 转发 → 协调器日志"两段管道里被逐层裁剪，且更新统计从未产出**；P464 首埋点只解决了"有没有在跑"，没解决"为什么不动"。

## 二、实施（改动最小化：仅 `serve_train_coordinator.py` tick 日志块，+90/-2，单 hunk L463-557）

### 2.1 取值路径查证（打点前实查，非臆测）

| 归因项 | 取值来源（真实存在） | 不可得项处理 |
|--------|----------------------|--------------|
| loss 分量 c/aux/ewc | `self._uo_orchestrator._loss_history[-1]`（train_step 末尾 L777 追加，未跳过步即本步）的 `consciousness_loss/aux_loss/ewc_loss` | — |
| aux 明细 | 同栈 `aux_details`（最多列 4 项） | 空则省略 |
| 脑区组件 | 同栈 `brain_component_losses`（v≥0=成功，-1.0=失败）→ `成功/总数`；无栈时回退 `result["brain_components_trained"]`（mixin L220 已转发） | — |
| LM 标量 | **不可得**（ctx `lm_loss_val` 死字段，见根因 2） | 如实标 `lm=n/a(未透传)` |
| batch 来源 | `batch["_source"]`（dataset_real/perception_stream） | 语料路径未盖章 → 如实标 `unstamped` |
| 样本计数 | `input_ids/labels/brain_state` 的 `shape[0]`（首个存在者） | 无张量 → `?` |
| 更新统计 | 编排器 `_optimizer.param_groups` 现场遍历：`有梯度参数数/可训练参数数` + step 后残差梯度 L2（clip 已作用，标注 post-step） | placeholder 模式 → `upd=n/a(无 backward/step)`；无 optimizer → `opt=n/a` |
| engine_placeholder 分量 | `result` 自带 `vision_recon/audio_recon/lm_loss/cognitive_alignment` | 无 backward/step → 更新统计 n/a |

### 2.2 diff 片段（前 → 后，L463 起）

前（原 P464 埋点）：

```python
        if isinstance(result, dict):
            _total = result.get("total")
            _loss = float(_total) if _total is not None else None
            logger.info("训练-服务协调器: tick 训练步完成 loss=%s (累计训练步=%d, mode=%s)",
                        "%.2f" % _loss if _loss is not None else "-",
                        self._total_trained_steps,
                        result.get("mode", "unknown"))
            self._last_loss = _loss
```

后（P879-3，完整块见文件 L463-557；打点整体包在 try/except L8 内，异常降级为原日志，不阻断训练）：

```python
        if isinstance(result, dict):
            _total = result.get("total")
            _loss = float(_total) if _total is not None else None
            # [P879-3] tick 归因打点：loss 分量 / batch 来源 / 更新统计。
            # 只读本 tick 真实对象（result / batch / 已缓存 orchestrator），不可得项
            # 如实标 n/a，禁止伪造；纯观测，不改训练语义。L8：打点异常不阻断训练。
            _mode = result.get("mode", "unknown")
            _attr = ""
            try:
                # batch 来源 + 样本计数（_source 由各建批函数盖章；语料路径未盖章→unstamped）
                ...
                # loss 分量（orchestrator_real 读 _loss_history[-1]；placeholder 读 result 分量表）
                ...
                # 更新统计（主优化器 param_groups：grad_params + post-step 残差梯度 L2）
                ...
                _attr = "[src=%s n=%s] [%s] [%s]" % (...)
            except Exception as _attr_e:  # noqa: BLE001 — L8
                logger.debug("训练-服务协调器: P879-3 归因打点降级: %s", _attr_e)
                _attr = ""
            logger.info("训练-服务协调器: tick 训练步完成 loss=%s (累计训练步=%d, mode=%s) %s",
                        "%.2f" % _loss if _loss is not None else "-",
                        self._total_trained_steps,
                        _mode,
                        _attr)
            self._last_loss = _loss
```

**未触碰**：`_train_step` 训练语义、`_vocab_gate()`、世界模型预测、内存保护段、`_loss_history` deque 记录逻辑；未改 `serve_train_coordinator_orchestrator_mixin.py`（世代注册 `_register_orchestrator_generation` 属另一线）；未改任何 configs（routes.yaml/weight_registry.yaml 等他线在途）。

## 三、验证

### 3.1 语法与静态

- `py_compile serve_train_coordinator.py` → **PASS**。
- `git diff --stat`：单文件单 hunk（L463 起，+90/-2），无越界改动。
- 新增区域行宽全部 ≤100 字符（规则 G）。
- 架构审查 `scripts/architecture_audit.py`：本文件仅存 **CODE-LEN-001**（HEAD 基线即 1005 行 >1000，存量超长，非本次新增类别）；无新增 WARNING 类型、无 ERROR 指向本块。

### 3.2 只读探针（`tmp/probe_p879_3_tick_attr.py`，P297 不提交，用完即删）

不实例化重型编排器/模型（P866），两段验证：

- **A 静态核对**：编排器返回 dict 六分量键、`_loss_history`、`_optimizer`、mixin 转发 `brain_components_trained`、`lm_loss_val` 确为死字段、感知/数据集批盖章 `_source`、语料批未盖章 —— 14 项全 PASS。
- **B mock 复刻内联提取**（与 Edit 同构，小张量）：
  - orchestrator_real + dataset_real：`[src=dataset_real n=2] [c=0.1200 aux=0.0300 ewc=0.0500 auxd=thalamus:0.110,hippocampus:0.090 brain=1/2 lm=n/a(未透传)] [grad_params=1/2 grad_norm=1.4142(post-step)]` 全字段 PASS；
  - engine_placeholder + 语料批：`[src=unstamped n=2] [lm_loss=0.4000 cognitive_alignment=0.1000] [upd=n/a(placeholder 无 backward/step)]` 诚实标注 PASS。

### 3.3 下实例应看到的日志锚点（现运行 PID 86168 不 kill，修复下实例生效）

下次启动后，`mode=orchestrator_real` 的 tick 行尾应出现三段方括号：

```
tick 训练步完成 loss=xx.xx (累计训练步=NNN, mode=orchestrator_real) [src=<dataset_real|perception_stream|unstamped> n=<B>] [c=… aux=… ewc=… auxd=… brain=<成功>/<总数> lm=n/a(未透传)] [grad_params=<有梯度>/<可训练> grad_norm=…(post-step)]
```

`mode=engine_placeholder` 时：`[src=… n=…] [vision_recon/audio_recon/lm_loss/cognitive_alignment=…] [upd=n/a(placeholder 无 backward/step)]`。

**平台期判读方法**：`grad_params=0/N` 或 `grad_norm≈0` → 参数未更新（对应历史 max|Δ|=0）；分量长期不动 → 定位到具体分量；`src=unstamped` → 本步走语料路径。

## 四、遗留与边界

1. **LM 标量死字段未修**：`orchestrator.py` 未把 `outputs["lm_loss"]` 标量写入 `ctx["lm_loss_val"]` 属编排器内部，超出本线"仅改协调器 tick 块"边界，本线只如实标 n/a；根治需另立专项改 orchestrator（不在本次范围）。
2. **语料批无 `_source` 戳**：`_adapt_real_batch` 未盖章，打点只能报 `unstamped`；补戳需改建批函数，越出本线边界，遗留。
3. **grad_norm 为 post-step 残差范数**（clip 已作用、非 clip 前），且只覆盖主优化器参数；脑区组件各自独立 Adam（`_train_brain_components`）不在主优化器内，未统计。
4. **CODE-LEN 存量超长**：HEAD 基线 1005 行已超 1000，本线按边界要求不做 Mixin 拆分；拆分另立专项。
5. **未碰**：世代注册（另一线）、routes.yaml/weight_registry.yaml/sandbox.py/fusion_weight.py/quantum_neuron.py/_features.py 等他线在途文件；生产实例 PID 86168 全程只读未 kill/未挂钩子。
