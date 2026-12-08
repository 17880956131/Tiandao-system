# P685 four_head 扩散分支受控接线与生产启用核实专项

> 周期：任务1（用户已拍板受控启用）
> 上游：P678（commit a653d792，build_universal_mapping 新增 target_namespace="four_head" 分支）
> 前置环境变化：P674（11a989dc）GGUF 装配缓存 four_head 分区隔离硬化；HEAD 已至 3e65be0b（P682-P683 他线交付）
> 状态：**旋钮已接线并单元级验证；生产 enabled 保持 P401=false 未翻转（受控保留，非崩溃回滚）**

---

## 一、任务定位

P678 证明 `pretrained_inject_gguf.py` 的 `build_universal_mapping` 新增了配置驱动的 `target_namespace="four_head"` 分支，但**全项目无任何调用方传值**（`target_namespace` 仅出现在 P678 doc、统一索引、`pretrained_inject_gguf.py` 三处）。本任务把这条分支接进生产装配的消费点，受控验证，失败即回滚，不虚标"已启用"。

---

## 二、P401 关闭原因核实结论（先查再动）

`configs/model/pretrained.yaml` 原文：

```yaml
enabled: false  # [P401] 关闭预训练种子层加载，改为冷启动训练
```

**结论：P401 是 deliberate 冷启动策略决策，非装配崩溃类原因。**
- 无崩溃 stack、无"临时关闭待修"字样；语义是"改为冷启动训练"的主动选择。
- 因此 P674/P678 不需要"消除崩溃"才能启用；启用的真实门槛是下面第六节列出的运行时前提，而非历史故障。

---

## 三、现状核实（P674 之后的环境）

1. **生产有两条并行种子路径**：
   - (A) `seed_layer_loading_mixin.py::_load_seed_layers`（DynamicBrainAssembler Phase1.5，`dynamic.py` 无条件调用，gated by `pretrained.enabled`，当前 false=no-op）。**本任务接线点**。
   - (B) `whole_brain_standard_lang_mixin.py::_init_standard_language_from_config`（WholeBrainTrainingEngine，gated by `train_infer_loop.yaml standard_language.enabled=true`，加载 DeepSeek-R1-Distill-Qwen-1.5B → LoopWeightInjector 28→6 层×4 循环扩散到四头）。**该 yaml 在禁碰清单，本任务不改**。
2. **source 路径已失效**：pretrained.yaml sources 指向 `data/models/gguf/qwen/*.gguf`（目录存在但空）；真实文件在 `data/models/llm/qwen_gguf/`（Qwen2.5-0.5B 397MB、Qwen3-0.6B 484MB、Qwen3.5-0.8B 518MB 三文件齐）。
3. **装配缓存现状**：`data/weights/assembly_cache/lang_layer_assembly.pt.{embedding,layer_0..27,lm_head,misc}.pt`（28 层 DeepSeek 分片，**无 four_head 分片**）。
4. git 干净性：`pretrained_inject_gguf.py` 与映射逻辑本任务**未改**（P678 已建分支，直接消费）。

---

## 四、配置变更（P363 配置化，不硬编码）

### 4.1 `configs/model/pretrained.yaml`（改前 → 改后）

```diff
 pretrained:
   auto_download: false
-  enabled: false  # [P401] 关闭预训练种子层加载，改为冷启动训练
+  enabled: false  # [P401] 关闭预训练种子层加载，改为冷启动训练（刻意策略决策，非崩溃类原因）
+  target_namespace: four_head   # [P685] 切向 four_head；缺省回退 self_assembling
```
- `enabled` **保持 false**（P401 不翻转，理由见第六节）。
- 新增 `target_namespace: four_head`，带回滚注释：改回 `self_assembling` 或删除本行即恢复历史命名空间。

### 4.2 `src/common/L4_0_engines/training/seed_layer_loading_mixin.py`（接线点）

```diff
   blend_method = pretrained.get("blend_method", "weighted_sum")
+  target_namespace = pretrained.get("target_namespace", "self_assembling")   # 缺省回退零回归
 ...
-  res = gguf_to_state_dict(seed_path)
+  res = gguf_to_state_dict(seed_path, target_namespace=target_namespace)
```
- 选此接线点原因：它正是 P678 定位的断点本身；且 gated by `enabled=false`，对其他 `gguf_to_state_dict` 调用方（weight_mapping_loader / pretrained_inject_tree / generation_curriculum）零波及。

---

## 五、受控装配验证数字（CPU，TIANDAO_NO_GPU=1）

| 检查项 | 结果 | P678 对照 |
|---|---|---|
| config 读到 target_namespace | `four_head` ✓ | — |
| four_head 分支键数/命名 | 290 键，arch=qwen，layers=24，`embedding.weight`/`layers.0.norm1.weight`/`layers.0.down_proj.weight`，无 core_encoder 泄漏 | 290 ✓ |
| self_assembling 零回归 | 288 core_encoder 键、0 个 `layers.<数字>.` 骨干键泄漏；映射字典=459 | 459 ✓ |
| FourHeadLanguageModel(n_layers=24) state_dict | 377 键 | 377 ✓ |
| 注入 matched / unexpected | matched=290 / unexpected=0 | 290 ✓ |
| 四头专有 missing（模型有/GGUF 无） | **87**（cognitive_gate/awareness_gate 等，随机初始化保留） | 87 ✓ |
| post==gguf 抽样断言 | **12/12 PASS**（embedding/output_norm/layers.0/11/23 跨层跨键，数值逐位相等） | 39/39（子集）✓ |
| 幂等（同种子两次装配） | max_diff=0.0，diff_keys=0 | 0.0 ✓ |

> 注：脚本调试中澄清三点——(1) state_dict 键数=GGUF 张量数恒为 290，P678"459"是映射字典大小非 state_dict；(2) self_assembling 顶层 `layers.embedding`/`layers.output_norm` 是历史命名，非泄漏；(3) 幂等须紧贴 seed reset 后各建一模型，否则 gguf 提取消耗 RNG 导致误判。

---

## 六、启用结论（诚实）：保持 enabled=false，不强行翻转

**决定不翻转 P401。** target_namespace=four_head 旋钮已接线并单元级验证，但生产 `enabled` 仍为 false，三点理由：

1. **source 路径失效**：sources 指向空目录 `gguf/qwen/`；若 enabled=true，`auto_disable_on_missing_seed: true` 会自动降级为 realtime 模式 = 实际零注入。要真正启用必须先把 sources 改指 `data/models/llm/qwen_gguf/`。
2. **生产四头已被并行路径种入**：`train_infer_loop.yaml standard_language.enabled=true`（禁碰）走 DeepSeek-R1-Distill-Qwen-1.5B → LoopWeightInjector 扩散路径。Phase1.5 直接翻转会与该路径对同一四头组件重复注入。
3. **对象对齐未决**：Phase1.5 服务于 DynamicBrainAssembler._regions，而体检测到的 `four_head_language_model` 挂在 wernicke_area；两者是否同一实例需在 sources 修正后专项确认，不能盲翻。

---

## 七、几何体检前后对比（scripts/geometry_diagnose.py，P667 口径）

| 状态 | four_head_language_model strict_3d ent | curv | shape |
|---|---|---|---|
| 基线 CSV（data/state/geometry_baseline.csv） | 0.1037 | 1.2804 | 8x32x896 |
| 本专项当前生产态（enabled=false） | **0.1042** | 1.2966 | 8x32x896 |
| Δ | +0.0005（在 baseline entropy_std=0.0231 内）| +0.016 | — |

**结论：配置改动运行期零漂移**——four_head 仍在随机基线区间（0.10 量级）。
- P678 的注入态 ent≈2.0（2.0237）仅在单元级 post==gguf 12/12 中证实；本生产态因 enabled=false 未进入注入态，故 ent 仍在基线，这与第六节"不翻转"一致，不是缺陷。
- 其余已诊断组件（cerebellum/motor_cortex/pulse_encoder/amygdala/vision_encoder 等）数值与基线一致，无漂移。

---

## 八、验证门禁

| 门禁 | 结果 |
|---|---|
| pytest（test_verify_basic_loss_fix.py + test_smoke.py） | **654 passed / 0 failed**（73.39s，=P678 基线）|
| 架构审查（architecture_audit.py） | ERROR=2 / WARNING=2 **全部为存量**（adb_sensor_bridge、xpu_worker_client 未注册；training_engine.py 1031 行、dashboard.py 1037 行），改动文件零新增；训练孤岛=0 |
| pre-commit（两改动文件） | 7 hook **全 Passed，exit 0**；契约基线遗留 26 条不阻断，无新增；Config Sync Gate Passed |

---

## 九、回滚预案

- **轻量回滚（命名空间）**：pretrained.yaml 把 `target_namespace: four_head` 改回 `self_assembling` 或删除该行。因 enabled=false，运行期本就无行为变化。
- **完全回滚**：`git checkout -- configs/model/pretrained.yaml src/common/L4_0_engines/training/seed_layer_loading_mixin.py`。
- 本次未发生装配冒烟崩溃或体检回归，故未触发回滚；保留预案如下次启用（修正 sources 后）出现回归时执行。

---

## 十、诚实边界

1. **数值断言 ≠ 语义验证**：post==gguf 是权重张量级逐位精确相等，只证明"GGUF 权重被正确写入模型同名参数"，不证明四头已获得 Qwen 的语言/语义能力。
2. **几何 ent ≠ 认知功能**：ent≈2.0 是内部激活分布的非线性度量升高，不是"四头已会对话"的证据。
3. **生产未启用**：本专项交付的是"target_namespace 旋钮已接线 + 单元级验证通过 + 运行期零漂移"的**待激活态**；不是"生产已翻转 enabled 完成启用"。真正启用需后续轮修正 sources 路径并确认 Phase1.5 与 LoopWeightInjector 的对象对齐后单独决策。

---

## 十一、产物清单

- 配置：`configs/model/pretrained.yaml`（+target_namespace: four_head，enabled 仍 false）
- 代码：`src/common/L4_0_engines/training/seed_layer_loading_mixin.py`（读配置并透传 gguf_to_state_dict）
- 未改：`pretrained_inject_gguf.py`（P678 分支直接消费）
