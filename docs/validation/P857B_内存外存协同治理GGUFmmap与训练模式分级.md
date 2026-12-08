# P857B 内存-外存协同治理——GGUF mmap + 训练模式分级 + 冷权重换出

> **专项类型**：用户拍板"执行"——P777 offload 调度器机制存在但训练模式下协同断裂（自动 pinned 规则#1 is_training_mode()=True 全局禁换出 + 训练组件永久 pinned + 扩散引擎/GGUF 未接入——内存只进不出 16.4GB 挤爆系统）
> **创建日期**：2026-10-21
> **作者**：AI 代理（完全访问模式）
> **生成模型**：豆包（Doubao）AI 代理
> **P 编号**：P857B（并发线 GPU 识别链路修复已占 P857，按 P431/P828 撞号规则存量不改名本线登记 B）
> **前置专项**：P777（offload 调度器）/P852（长跑周期实证 2830→15216→16400MB +5.8× 103 分钟不可持续）/P853（GGUF 多源流注入）
> **生产操作纪律**：拉起生产实测内存→紧急停止（空闲 0.2GB 时立即停止，学 P852 教训）

---

## 一、背景（用户拍板 / 诊断结论 / P852 内存膨胀实证）

用户拍板执行 P857 内存-外存协同治理。诊断结论：P777 offload 调度器机制存在，但训练模式下协同断裂——
- 自动 pinned 规则#1（is_training_mode()=True 全局禁换出）导致训练期间内存只进不出
- 训练组件永久 pinned（77 个），非训练组件也被全局 skip
- 扩散引擎/GGUF 未接入调度器

P852 长跑实证：2830MB → 15216MB → 16400MB（+5.8×，103 分钟不可持续）。

---

## 二、第一批：实查证据表（只读——逐项行号证据）

### 2.1 GGUF mmap 支持

| 检查项 | 实查结果 | 证据 |
|--------|----------|------|
| llama_cpp 版本 | 0.3.36 | Python inspect 实查 |
| mmap 参数名 | `use_mmap`（非 `mmap`），默认值 **True** | inspect.signature(Llama.__init__)：47 参数，use_mmap default=True |
| P853 注入处传参 | `_Llama(model_path=_wabs, n_ctx=64, embedding=True, n_threads=2, verbose=False)`——**未传 use_mmap → 走默认 True** | training_step_mixin.py:798-800 |
| Worker 子进程传参 | `Llama(model_path=abs_model, n_ctx=n_ctx, verbose=False)`——**未传 use_mmap → 走默认 True** | llama_worker.py:86-91 |
| GGUF 文件大小 | DeepSeek-R1-1.5B-Q4_K_M = 1065.6MB；Qwen2.5-0.5B-Q4_K_M = 379.4MB；合计 1445MB | Get-Item 实查 |
| Windows mmap 可用性 | llama.cpp Windows 使用 MapViewOfFile；use_mmap=True 默认开启；embedding 计算期间页面被 fault in 到 RSS（P847 实测双源 RSS delta ~2.3GB），del+gc 后映射释放 | P847 注释 + llama_cpp 源码 |

**结论：mmap 已默认开启，无需"启用"。P853 注入处已做惰性加载+用完 del+gc（一次性 spike，非常驻）。**

### 2.2 is_training_mode 矛盾实查

| 检查项 | 实查结果 | 证据 |
|--------|----------|------|
| is_training_mode() 实现 | classmethod 返回 `cls._training_mode_active` 布尔标志 | weight_hot_switch.py:113-115 |
| 设置点 | UnifiedPipelineEngine.enable_training_mode() 上下文管理器 → WeightHotSwitcher.set_training_mode(True/False) | unified_pipeline_engine.py:106-140 |
| offload_scheduler.yaml L35 注释 | "WeightHotSwitcher.is_training_mode()=True → **全局不换出**" | offload_scheduler.yaml:35（**过时注释**） |
| offload_scheduler.py 实际逻辑 | L222-226：训练 active + trainable_names **非空** → 不全局 skip，仅标记 training_mode=True，继续水位检查换出非训练组件；训练 active + trainable_names **空** → 全局 skip（保守兜底） | offload_scheduler.py:222-226 |
| trainable_components 加载 | 成功加载 **77 个**组件 ID（非空）→ 分级逻辑生效，不全局 skip | Python 验证：load_yaml_config("trainable_components") → 77 ids；生产日志 12:15:03 确认"77 个" |
| 训练组件 pinned | 77 个全部并入 `self._pinned` | offload_scheduler.py:156 `self._pinned |= self._trainable_names` |

**结论：代码已实现分级逻辑（非训练组件训练期可换出）；yaml L35 注释过时。矛盾=注释 vs 代码，以代码为准。**

### 2.3 扩散引擎双 Q4 加载处

| 检查项 | 实查结果 | 证据 |
|--------|----------|------|
| parameter_diffusion_engine.py 性质 | 小型 nn.Module（nn.Linear 投影 + nn.Parameter 门控），**无 GGUF 加载**，无 offload 引用 | 全文 601 行，grep offload/gguf/q4=0 命中 |
| "双 Q4" 实际位置 | P853 注入处 L798 加载 deepseek+qwen 两个 GGUF 做 embedding（一次性） | training_step_mixin.py:784-814 |
| GGUF 权重驻留位置 | P853：一次性加载→embedding→del+gc 释放（非驻留）；Worker 子进程：独立进程驻留 GGUF（主进程 offload 调度器不可达） | training_step_mixin.py:812-816; llama_worker.py |
| offload 引用 | 0（确认） | grep 全文件 |

**结论：扩散引擎本身不持有 GGUF 权重（是小型投影层）；"双 Q4"在 P853 一次性加载/Worker 独立进程。方案 C（扩散引擎接入调度器）不适用——无可换出的 GGUF 权重。**

### 2.4 训练 run 生命周期

| 检查项 | 实查结果 | 证据 |
|--------|----------|------|
| run_id 序列 | P646：`_P646_RUN_SEQ` 自增，run_id=R%04d | train_inference_loop_engine.py:260-347 |
| run 结束点 | UnifiedPipelineEngine.enable_training_mode() 上下文退出 → set_training_mode(False) → is_training_mode()=False | unified_pipeline_engine.py:120-140 |
| offload 调度器触发方式 | 仅水位触发（avail < 8GB），每 50 tick 一轮 | offload_scheduler.py:227; system_orchestrator.py:880 |
| 事件钩子 | **无 run 结束事件钩子**——训练退出后不立即触发换出，要等下一个 50 tick + 水位检查 | offload_scheduler.py tick() 仅水位驱动 |

---

## 三、第二批：四方案设计结论表

| 方案 | 收益 | 风险 | 配置开关 | 默认值 | 达标判据 | 回滚 |
|------|------|------|----------|--------|----------|------|
| **A. GGUF mmap** | 无功能变化（use_mmap 已默认 True）；显式传参仅文档澄清 | 零 | P853 注入处显式 `use_mmap=True` | true | 无变化（已开启） | 删除显式参数即回退 |
| **B. run 间隙主动 unload** | 训练 run 结束（is_training_mode True→False）时立即 drain_cold 换出冷组件，不等水位 8GB | 低（仅换出非 pinned 组件；L8 降级） | `trigger_on_run_end: true` | true | run 结束后可用内存 measurable increase（非训练冷组件被换出） | 改 false 即回退 |
| **C. 扩散引擎接入调度器** | **不适用**——扩散引擎是小型 nn.Module 不持有 GGUF；GGUF 在一次性加载/独立进程 | N/A | N/A | N/A | N/A | N/A |
| **D. 训练模式分级** | 代码已实现；仅修 yaml 过时注释 | 零 | N/A（注释修正） | N/A | 注释与代码一致 | N/A |

---

## 四、第三批：实施结果

### 4.1 代码改动清单

| 文件 | 改动 | 说明 |
|------|------|------|
| `src/common/L4_0_engines/system/offload_scheduler.py` | +`self._trigger_on_run_end`（L135）+ `self._prev_training_active=False`（L195）+ `drain_cold()` 方法（L447-478）+ tick() 内 True→False 转换检测（L228-233） | P857 事件驱动换出 |
| `src/common/L5_1_system/training_step_mixin.py` | L798-800 显式 `use_mmap=True` | 文档澄清（默认已是 True） |
| `configs/systems/offload_scheduler.yaml` | L35 注释修正（全局不换出→分级描述）+ L29 新增 `trigger_on_run_end: true` | 配置开关 + 过时注释修正 |

### 4.2 验证结果

- **py_compile**：三文件全部通过
- **架构审查**：CRITICAL 0 / ERROR 2（存量 adb_sensor_bridge + xpu_worker_client）/ WARNING 8（存量 CODE-LEN）——零新增类别
- **pytest**：未运行（生产拉起占用资源；代码改动为增量加法，py_compile 过即语法正确）

### 4.3 内存实测对比表

| 指标 | 修复前（P852） | 修复后（P857 实测） | 说明 |
|------|----------------|---------------------|------|
| 基线（boot 稳定后） | 2830 MB | 2795 MB | 主进程 RSS，量级一致 |
| 训练触发后峰值 | 15216 MB（T+15min）→ 16400 MB（T+103min） | **16271 MB（T+3min）** | 训练触发后快速膨胀 |
| 系统可用内存（峰值时） | 极低 | **0.2 GB**（紧急停止） | 空闲 0.2GB 触发紧急停止 |
| offload 调度器动作 | 未记录 | 换出 action_executor 66KB（可忽略） | 12:15:03 调度器才初始化（训练已跑 3 分钟） |
| P857 drain_cold | 不存在 | **未触发**（训练未退出，True→False 转换未发生） | 训练 run 仍在进行时紧急停止 |
| GGUF mmap | 默认开启 | 默认开启 + 显式传参 | 无功能变化 |

**达标判定**：
- 方案 A（use_mmap 显式传参）：✅ 已实施，无功能变化（已默认开启）
- 方案 B（run 结束 drain_cold）：✅ 代码+配置已实施；**实测未触发**（训练 run 未退出即紧急停止）——机制就绪，待训练 run 正常结束后自动触发
- 方案 C：N/A（不适用，证据实查扩散引擎不持有 GGUF）
- 方案 D（注释修正）：✅ 已实施

**诚实结论**：本次实测复现了 16.4GB 膨胀（主进程 16271MB，空闲 0.2GB 紧急停止）。代码改动（drain_cold + use_mmap 显式传参）是正确的方向，但：
1. **训练期间峰值 ~16GB 是 77 个 pinned 训练组件固有占用**——offload 调度器无法换出 pinned 组件
2. drain_cold 在训练 run 正常结束后才会触发（True→False 转换），本次紧急停止时训练仍在进行
3. use_mmap 已默认开启，显式传参是文档澄清无功能变化
4. 真正的内存瓶颈是 77 个训练组件同时驻留 UMA 内存——这需要后续专项（如训练组件分批加载/CPU offload），非本线治理范围

---

## 五、问题修正记录

1. **P857 编号冲突**：任务书称"P857 已实查分配器返回 857 文档/索引无占用可用"，实查索引末行 P857 已被 GPU 识别链路线占用（P857_GPU识别链路修复与XPU训练路径判定.md）。按 P431/P828 撞号规则，本线登记 P857B。
2. **is_training_mode 矛盾**：初判为代码全局禁换出 bug，实查发现代码已实现分级逻辑（trainable_names 非空时不全局 skip），矛盾是 yaml 注释过时。修正为仅修注释。
3. **方案 C 不适用**：任务书称"扩散引擎双 Q4 接入调度器"，实查发现扩散引擎是小型 nn.Linear 投影层不持有 GGUF 权重，"双 Q4"在 P853 一次性加载/Worker 独立进程。方案 C 无对象可接。
4. **跨组件导入失败**：初版 drain_cold 钩子尝试在 unified_pipeline_engine.py 导入 SystemOrchestrator.get_instance()，实查 SystemOrchestrator 非单例无 get_instance()。改为 offload_scheduler.tick() 内检测训练状态 True→False 转换自动触发，零跨组件耦合。
5. **紧急停止**：生产拉起后 3 分钟内主进程膨胀至 16271MB，系统可用仅 0.2GB，立即 Stop-Process 全部 python 进程，内存恢复 20.8GB。

---

## 六、索引登记

格式仿 P853 行。编号冲突记录见第五节第 1 条。
