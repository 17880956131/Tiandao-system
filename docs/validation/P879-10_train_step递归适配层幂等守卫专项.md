# P879-10 全脑 train_step `maximum recursion depth exceeded` 递归专项：适配层幂等守卫收口与未复现证据边界

> **生成日期**：2026-10-25 ｜ **作者**：天道系统 AI 递归定位线（豆包 Doubao 子智能体；生成模型版本不可见，不编造模型名）｜ **生成方式**：本地代码/日志/探针实查，无模拟/合成数据（遵守规则Q）｜ **复核**：本线自查，未独立复核
> **工具来源**：本地实查（logs/tiandao.log、logs/modules/*_44632.log、src/、tmp/ 隔离探针）
> 关联：P879-7（守卫白名单放行 `_backward_and_step/_zero_grad_and_prepare`）、P879-8（放行 `_compute_consciousness_loss/_compute_controller_loss`）、P148（AutoTrainableAdapter 通用适配）、P372（引擎 train_step 适配）、P714（异常栈尾 1800 字符截断）、P869（loss 非有限判 -1.000 跳过 backward）、P430 A8（记忆回放 tick）、P145（禁独立训练器/验证脚本/补丁脚本）
> 状态：**适配层幂等守卫已落地并探针验证；生产完整循环帧未取得，主循环根因未被本地复现，见 §五 证据边界与待办**

---

## 一、现象（生产只读，PID 44632）

- logs/tiandao.log 14:32 / 14:42 / 14:45 记忆回放 tick（[P430 A8]）：82 组件真训练循环中，liquid、sensory、vision、vision_processing、shared_vision_backbone、liquid_multitau、jepa、unified_latent_space、laya_decision_bridge、perception、cerebellum_predictor 等大量组件 `train_step` 抛 `maximum recursion depth exceeded`，被 [P869] 判 loss 非有限 = -1.000 跳过 backward；tick 结论 step=0 卡住。
- 背景：P879-7/P879-8 守卫放行前，`if method is None: continue` 令 `_backward_and_step` 从未执行；放行后 82 组件首次走真训练循环，潜伏的递归才暴露（非这两次提交新引入——两次提交只改 orchestrator.py 守卫白名单，未碰任何包装层，git show e321cd9f / 62e40a65 已核）。

## 二、静态排查（已排除的向量，代码证据）

| 怀疑向量 | 代码位置 | 结论 |
|---|---|---|
| 引擎 `_auto_adapt_component` 单遍自引用 | whole_brain_component_mixin.py：捕获 `original_train_step=comp.train_step`（局部变量），`_adapted_train_step` 闭包调**局部 original**，最后才 `comp.train_step=闭包`；闭包不动态读 `comp.train_step` | 单遍不自引用 |
| 引擎适配叠加 | 仅在 `load_trainable_components_from_config`（L513）配置加载时跑一次；`register_component`（L221）不适配 | 单遍无叠加；**重复配置加载/热重载才会二次适配**（本线收口点） |
| 基类包装 | trainable_component.py BaseTrainableComponent 无装饰/无重写 train_step | 无包装 |
| 脑区协议包装自调 | brain_region_protocol_mixin.py 标准 L390 / 委托 L593 / legacy L756 均调捕获的 original 或 `self.train_step_legacy`，全 src grep 无包装内动态 `self.train_step()` 再入 | 不自调 |
| 全局 nn.Module monkey-patch | grep 仅 tiled_linear 等有限几处且 gated 到特定层名，非全局 | 非全局递归源 |
| 运行期 setrecursionlimit 调低 | 全项目仅 scripts/detect_circular_deps.py:82 设 10000，其余为黑名单字符串；实测 `sys.getrecursionlimit()=1000` 默认 | 未被压低 |
| XPU dispatcher 自身递归 | 本地 XPU 可用，干净 VAE 在 xpu 上前向+train_step 正常（loss≈1.50） | 排除 |
| precision_governance fp16 upcast | 默认 enabled=false，直接调 F.conv 不自调 | 排除 |

## 三、本线实锤并收口的自递归向量（P148 重复注册）

**可证明的自引用链**（auto_trainable_adapter.py `auto_register_all_trainable`）：

1. 旧逻辑 L676 / L682：`instance._original_train_step = instance.train_step`，随后 `instance.train_step = _generic_train_step.__get__(instance)`。
2. `_generic_train_step`（L154-156）先判 `if hasattr(self,'_original_train_step'): result = self._original_train_step(batch, gs)`。
3. 若同一 live 单例被二次注册（热加载 / 多次 auto_register / tick 重登记），第二次进入时 `instance.train_step` **已是 generic 包装**，旧逻辑再次执行 L682 → `_original_train_step = generic 包装自身`；generic L154 调 `self._original_train_step` = generic 自身 → L154 → 无限自递归，直达 depth 1000。

引擎 `_auto_adapt_component` 同理：二次配置加载会嵌套 `_adapted_train_step` 闭包链叠加。

### 修复 diff（最小化，仅幂等守卫，不改接口/不改注册方式）

**文件1：src/common/L4_0_engines/training/auto_trainable_adapter.py（P148 绑定区 L658-695）**

```diff
-                if not hasattr(instance, 'get_trainable_params'):
+                # [P879-10] 幂等守卫：重复注册（热加载/多次 auto_register）时，禁止把
+                # 已绑定的通用包装再次保存为 _original_train_step——否则 _original 指向
+                # generic 自身，generic → _original → generic 构成无限自递归（depth 1000）。
+                if getattr(instance, '_p148_adapted', False):
+                    pass
+                elif not hasattr(instance, 'get_trainable_params'):
                     instance.get_trainable_params = _generic_get_trainable_params.__get__(instance)
                     ...
                     instance.train_step = _generic_train_step.__get__(instance)
+                    instance._p148_adapted = True
                 else:
                     ...
-                                instance._original_train_step = instance.train_step
+                                if not hasattr(instance, '_original_train_step'):
+                                    instance._original_train_step = instance.train_step
                                 instance.train_step = _generic_train_step.__get__(instance)
+                                instance._p148_adapted = True
                     ...
-                        instance._original_train_step = instance.train_step
+                        if not hasattr(instance, '_original_train_step'):
+                            instance._original_train_step = instance.train_step
                         instance.train_step = _generic_train_step.__get__(instance)
+                        instance._p148_adapted = True
```

**文件2：src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py（`_auto_adapt_component`）**

```diff
         # 5. train_step 返回值适配 → 自动包装成 TrainStepResult
+        # [P879-10] 幂等守卫：重复适配（多次配置加载/热重载）时跳过二次包装，
+        # 避免嵌套 _adapted_train_step 链叠加、或把已包装闭包误存为 original。
+        if getattr(comp, '_p372_adapted', False):
+            return
         original_train_step = comp.train_step
         ...
         comp.train_step = _adapted_train_step
+        comp._p372_adapted = True
```

两处均 py_compile 通过；architecture_audit 无新增 WARNING（现存 CODE-LEN/REG-001 均为存量）。未新建独立训练器/验证脚本/补丁脚本，未改组件注册方式（守 P145）。

## 四、探针验证（tmp/ 隔离，未提交；四项闸门 PASS=8 FAIL=0）

探针：`tmp/probe_recursion_fix_verify_p879.py`，输出 `tmp/probe_verify_out.txt`。

| 闸门 | 实测 | 结果 |
|---|---|---|
| ① 无 RecursionError | wifi_csi 干净 VAE 连续 5 步 train_step 无递归 | PASS |
| ② loss 有限 | 5 步 loss 均 finite | PASS |
| ③ backward 真执行 | grad 非零 + AdamW exp_avg state 更新 | PASS |
| ④ step 推进 >0 | global_step 1→5 | PASS |
| P148 幂等 | 二次注册 `_original_train_step` 不被 generic 覆盖（同一闭包保留），generic 调用无递归 | PASS |
| 引擎适配幂等 | 二次 `_auto_adapt_component` 返回同一闭包、不嵌套 | PASS |

**修复前/后对比诚实说明**：本地 CPU 与本地 XPU 新鲜装配均**未复现生产递归**（见 §五），故不存在"本地修复前 recursion → 修复后消失"的同环境对照；上述 PASS 证明守卫本身不破坏健康路径的前向/反向/步进，并消除了 P148 二次注册自递归这一可证明向量。生产为原始故障环境。

## 五、证据边界（规则Q 诚实标注，不可隐瞒）

1. **生产完整循环帧未取得**：P714 处理器（whole_brain_component_mixin.py L983-984）只保留 `format_exception(...) [-1800:]`，循环用户帧被截断在可见尾帧上方；logs/modules/*_44632.log 同被截断，无未截断完整栈。
2. **本地无法复现**：① 直调 shared_vision_backbone/LightweightBackboneAdapter/干净 wifi_csi 均 OK；② 真实引擎 `WholeBrainTrainingEngine(orchestrator=None, device='cpu')` + `load_trainable_components_from_config("unified_training")` 装 64 组件直调，jepa 报 2×64×128×256 维度错（非递归）、unified_latent_space Boolean ambiguous、vision_processing 缺键、perception 未装配，**全部无 RecursionError**；③ auto_register 引导后端合并 131 对象富批次直调 → 递归组件 0；④ 经统一入口 train_component_step（P652/P377/P375）富批次 → 0 递归；⑤ settrace 紧循环探测器仅命中 torch 内部 `__hash__`/`nn.Module.__getattr__` 合法重复（误报），无真实用户自循环；⑥ 本地 XPU 干净 VAE 正常。
3. 生产尾帧收敛进 torch nn 容器（Sequential.forward `input=module(input)` / conv._conv_forward / F.layer_norm），与 P148 generic 自递归（应出现 generic 帧）不完全吻合，提示生产主循环可能另有一条 live-only 路径（依赖长进程装配/检查点权重/重注册状态，本地新鲜环境不具备）。**本守卫收口的是"重复适配自绑定"向量，尚未被证明即生产主循环根因。**

## 六、待办（需重启实例后才能闭合，本线不执行重启）

1. 延长 P714 traceback 保留长度（或对 RecursionError 单独打印完整循环去重帧），重启后取得未截断循环帧，定位生产主循环真实 pair。
2. 检查长进程内是否发生二次 auto_register / 二次配置加载 / 热重载导致 P148 绑定重复（本守卫已对此兜底）。
3. 并行线边界：mcgm_cognitive_bridge 64 vs 128 维度错配（mcgm_cognitive_bridge.py L232 F.cosine_similarity）属另一线，本线未改。

## 七、是否需重启运行实例

**需重启实例才能让守卫在生产生效并取得闭合证据。** 理由：适配/绑定在 boot 期一次性完成，运行中进程不会重跑装配，旧包装已在内存；且需重启后配合延长 P714 栈长以暴露真实循环帧。本线全程只读，未 kill/未重启 PID 44632 / 50224 / 54740 / 43324。

## 八、综合联合训练验证（2026-10-25，探针 tmp/probe_comprehensive_verify_p879.py，PASS=7 FAIL=0）

真实引擎 `WholeBrainTrainingEngine(orchestrator=None, device='cpu')` + `load_trainable_components_from_config("unified_training")` 装配 64 组件，另直接实例化维度修复线产物 `MCGMCognitiveBridge`。

**Phase A 冒烟（64 组件 + mcgm）**：OK=53，**recursion=0**；tensor_size=5（jepa 768×64 vs 128×256、vision_localizer 4×64 vs 128×4096、vision_understander、confidence_marker、adversarial_red_team——通用探针批次维度不匹配，非递归）；other=5（vision_encoder/vision_processing 缺 image_flat 键；audio_encoder/language_model 配置预挂 XPU 权重 vs 探针 cpu 设备错配；multi_hypothesis_world_model csi 64≠latent 128）。以上均非递归、非 mcgm 修复点。

**Phase B 联合训练 5 步（训练集 7：mcgm_cognitive_bridge、sensory、liquid、shared_vision_backbone、wifi_csi、liquid_multitau、laya_decision_bridge；共享 AdamW）**：

| 闸门 | 实测 |
|---|---|
| ① 无 RecursionError | rec_err=[]（5 步） |
| ① 无 tensor size 错误 | size_err=[]（5 步） |
| ② loss 全有限 | finite_per_step=[T,T,T,T,T]；联合总loss 7.0803→6.9396→6.9535→6.7412→6.9347；mcgm 1.4086→1.3629→1.3738→1.3822→1.5391 |
| ③ backward 真执行 | grad 非零 6 组件：liquid/liquid_multitau/mcgm_cognitive_bridge/sensory/shared_vision_backbone/wifi_csi；AdamW exp_avg state 更新 |
| ④ step 推进 | global_step 1→5（>0） |

诚实边界：laya_decision_bridge 在联合集中但无非零 grad（近零/无操作损失，不影响闸门）；Phase A 的 size/other 项是通用探针批次键/设备/维度预期差异，需生产真实批次与 XPU 设备复跑，不在本线修复范围。
