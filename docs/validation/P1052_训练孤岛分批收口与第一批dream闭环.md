# P1052 训练孤岛分批收口：可复现盘点（42 个）与第一批真实数据闭环（dream_reconstruction）

> **状态**：只读盘点完成并以可复现 AST 口径纠正计数（**实测 42 个业务孤岛，不是 39**）；**第一批**（dream_reconstruction，6498 参数）与**第二批（synaptic_plasticity 386 + graph 1316 参数，见 §十三–十八）**均在真实语音跑通——loss 真实下降、共享单例、单 optimizer、权重唯一经 weight_save_contract 落 .nshard、重载形状正确、verify=True。第一批系统峰值 66.5% 超 65%（启动基线 66.2%、RSS 0.438GB，超限来自外部基线，见 §八，不冒充达标）；**第二批系统峰值 62.7%、第三批 60.3% 均 <65% 达标（RSS 分别 0.428/0.427GB，见 §十六、§二十二）。** 累计收口 4/42。
> **侧别**：训练侧（孤岛收口，分批；本批只改 1 个最小孤岛，未一次性全量实例化）
> **类型**：专项改造 + 可复现盘点 + 运行态实测留证
> **作者**：豆包 Doubao · OrganizeAgent
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见，按规则 U 诚实约束，不编造版本号）
> **复核**：参数量/字节/重载/verify 均为脚本现场实测；内存为 psutil 同步采样；推断项标注【判断】
> **生成日期**：2026-11-28
> **工具来源**：豆包（PowerShell；`.venv\Scripts\python.exe` Python 3.10.10 / torch 2.14.1+XPU，强制 CPU 运行；ffmpeg 解码；psutil 内存；ruff 来自 `C:\Users\17880\tools\analysis_env`；未加载任何第三方权重）
> **编号核验（规则 M）**：`scripts/allocate_p_number.py --next` 返回 1052；全仓 validation 文档与统一索引均无 P1052 占用，双重确认。
> **关联**：P1051（最小闭环范式）、P1050（权重存储契约，唯一保存入口）、P1047/P1048/P1049、P145（训练孤岛根治）、规则 Q、规则 R、规则 U、规则 V、规则 W、规则 X、规则 Z。

---

## 一、任务与边界

按指令推进训练孤岛合并收口，但**禁止一次性全量实例化**（板载内存不可扩，会爆），照 P1051 已验证范式（共享单例底层、重库懒加载、统一计算图/单 optimizer、唯一 weight_save_contract 保存入口）分批执行。要求：先只读盘点（路径/参数量/是否 `__init__` 自建底层/顶层 import torch·psutil·numpy/下游消费），再分批，每批独立提交、过 pre-commit/py_compile、总系统内存 <65%；先回报盘点 + 第一批落地证据，再继续后续批次。

### 事实分层（规则 Q）
- **[代码事实]**：可由源码、git、现场脚本实测复核；
- **【判断】**：基于结构/经验的推断，可被反例击穿。

---

## 二、盘点口径与"39 → 42"的诚实纠正（规则 Q，不迎合）

### 2.1 "39" 不是可复现计数
核查"39"来源：`architecture_audit` 按类名（`*Trainer`/`*TrainingEngine`）实测独立训练类 = **0**；全 src 有 64 文件含 P360 标记、101 文件含 `.backward()`、80 文件含 `torch.optim`。"39"实际出自 P1051 文档"其余 39 个训练孤岛"的**表述**，并非可复现计数。故不沿用该数字，建立可复现口径重测。

### 2.2 可复现 AST 口径（无 import 副作用，不实例化、不加载 torch）
- 候选 = `src` 下 `.py` 满足三选一：含 P360 标记 / 实例化优化器（`torch.optim` 赋值）/ 调用 `.backward()` → 得 **107 候选**（含大量统一引擎基础设施）；
- 按路径/文件名排除基础设施：`L2_0_tools/training`、`L3_0_base`、`L4_0_engines/infra|training|pipelines`、`L5_0_core/math/backends`、`L5_2_services`、`tests`，以及 `*mixin/adapter/backend/manager/pipeline/loop/executor/builder/bootstrap/cold_start/checkpoint/optimizer/trainer.py`；
- 收敛出 **42 个 P360 业务孤岛**；另有 **12 个 P360 文件属基础设施被排除**。
- 参数量：隔离子进程逐个无参实例化测 `numel`（torch 仅在子进程导入、测完即退，保持内存低）；构造需参数或失败的标"构造失败/部分失败"，不臆造。
- 下游消费：以类名在 src（排除自身/tests）检索，记录命中文件数。

原始数据：`tmp/p1052_inventory_full.json`（42 条，含 path/import、P360·opt·backward·trainloop 标记、init_selfbuild、顶层 t/p/n、lazy 标记、params_report、downstream）。

---

## 三、42 个业务孤岛完整清单（[代码事实]）

字段：参数量=无参实例化 numel（"构造失败"=需参数或异常）；init自建=是否在 `__init__` 自建重复底层；顶层 t/p/n=torch/psutil/numpy 是否模块顶层导入；opt/bw=是否实例化优化器/调用 backward；下游=类名在他处命中文件数（0=未测到真实消费）。

| # | 文件（src/common/ 下） | 参数量 | init自建 | 顶层t/p/n | opt/bw | 下游 |
|---|------|-------|---------|----------|-------|------|
| 1 | L4_0_engines/cognitive/dream/time/model.py | 8549 | 0 | 1/0/1 | 0/1 | 3 |
| 2 | L4_0_engines/cognitive/integrations/bridges/trainable/consciousness.py | 133401 | 0 | 1/0/1 | 0/1 | 0 |
| 3 | L4_1_models/cerebellum/cmac.py | 49472 | 0 | 1/0/1 | 0/1 | 3 |
| 4 | L4_1_models/cognitive/engine/graph.py | 16641 | 0 | 1/0/1 | 0/1 | 9 |
| 5 | L4_1_models/cognitive/language/generator.py | 132099 | 0 | 1/0/1 | 0/1 | 2 |
| 6 | L4_1_models/cognitive/vla/core.py | 部分无参实例化失败 | 0 | 1/0/0 | 0/1 | 1 |
| 7 | L4_1_models/emotion/amygdala.py | 24843 | 0 | 1/0/1 | 0/1 | 6 |
| 8 | L4_1_models/hilbert/consciousness_space.py | 17031 | 0 | 1/0/1 | 0/1 | 41 |
| 9 | L4_1_models/hilbert/extended.py | 0 | 0 | 0/0/1 | 1/1 | 0 |
| 10 | L4_1_models/hilbert/matrix_bridge.py | 0 | 0 | 1/0/0 | 0/1 | 0 |
| 11 | L4_1_models/liquid/variants/neurons.py | 44464 | 0 | 1/0/0 | 0/0 | 6 |
| 12 | L4_1_models/matrix/variants/multimodal.py | 33637376 | 0 | 1/0/1 | 0/1 | 12 |
| 13 | L4_1_models/multimodal/alignment_engine.py | 365056 | 0 | 1/0/0 | 1/1 | 2 |
| 14 | L4_1_models/multimodal/fusion/multimodal_real_data_trainable_component.py | 部分无参实例化失败 | 0 | 1/0/1 | 0/0 | 0 |
| 15 | L4_1_models/neural/brain_core.py | 53703 | 0 | 1/0/1 | 0/1 | 6 |
| 16 | L4_1_models/neural/cerebellum.py | 794816 | 0 | 1/0/1 | 0/1 | 12 |
| 17 | L4_1_models/neural/learning/distillation.py | 部分无参实例化失败 | 0 | 1/0/0 | 0/1 | 1 |
| 18 | L4_1_models/neural/neurotransmitter_systems.py | 31613 | 0 | 1/0/1 | 0/1 | 2 |
| 19 | L4_1_models/neural/special/motor_cortex.py | 59089 | 0 | 1/0/1 | 0/1 | 11 |
| 20 | L4_1_models/neural/subspace/universal.py | 19426048 | 0 | 1/0/1 | 0/1 | 3 |
| 21 | L4_1_models/neural/unified_neural_network.py | 构造失败 | 0 | 1/0/0 | 0/1 | 0 |
| 22 | L4_1_models/reinforcement_learning/algorithms/policy_optimization.py | 部分无参实例化失败 | 0 | 1/0/1 | 0/0 | 5 |
| 23 | L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py | 部分无参实例化失败 | 0 | 1/0/1 | 0/0 | 4 |
| 24 | L4_1_models/reinforcement_learning/unified_rl.py | 103579 | 0 | 1/0/0 | 0/1 | 2 |
| 25 | L4_1_models/sensory/auditory_attention_gate.py | 135873 | 0 | 1/0/1 | 1/1 | 1 |
| 26 | L4_1_models/sensory/encoder_alignment.py | 74241 | 0 | 1/0/1 | 1/1 | 2 |
| 27 | L4_1_models/sensory/prosody_intent.py | 42100 | 1 | 1/0/1 | 1/1 | 1 |
| 28 | L4_1_models/sensory/prosody_intent_trainable.py | 42100 | 1 | 1/0/1 | 0/0 | 0 |
| 29 | L4_1_models/sensory/speaker_embedding.py | 1410944 | 1 | 1/0/1 | 1/1 | 2 |
| 30 | L4_1_models/sensory/variants/audio_models.py | 部分无参实例化失败 | 1 | 1/0/1 | 0/0 | 6 |
| 31 | L4_1_models/sensory/vision_encoder.py | 767808 | 0 | 1/0/1 | 0/0 | 3 |
| 32 | L4_1_models/snn/architectures/spiking_cnn.py | 部分无参实例化失败 | 0 | 1/0/0 | 0/1 | 8 |
| 33 | L4_1_models/snn/architectures/spiking_rnn.py | 部分无参实例化失败 | 0 | 1/0/0 | 0/1 | 2 |
| 34 | L4_1_models/snn/learning/synaptic_plasticity.py | 10002 | 0 | 1/0/0 | 0/0 | 9 |
| 35 | L4_1_models/snn/processor.py | 127562 | 1 | 1/0/1 | 0/1 | 9 |
| 36 | L4_1_models/transformer/complete/training/system.py | 部分无参实例化失败 | 0 | 1/0/0 | 1/1 | 0 |
| 37 | L4_1_models/transformer/four/head/compat.py | 4803019 | 0 | 1/0/0 | 0/1 | 4 |
| 38 | L4_1_models/transformer/variants/deep_stack.py | 部分无参实例化失败 | 0 | 1/0/0 | 0/1 | 6 |
| 39 | L4_1_models/vision/dual_camera_learner.py | 0 | 0 | 1/0/1 | 1/1 | 0 |
| 40 | L4_1_models/vision/generative/vision/encoder.py | 1508614 | 1 | 1/0/1 | 1/1 | 2 |
| 41 | L4_1_models/world_model/core/base_model.py | 739841 | 0 | 1/0/1 | 0/1 | 3 |
| 42 | L4_1_models/world_model/models/unified.py | 863904 | 0 | 1/0/1 | 0/1 | 17 |

### 关键画像
- **`__init__` 自建重复底层（init自建=1，共 6 个；旧文曾误写"7 个"，第四批 §三十二 已复核纠正）**：#27 prosody_intent、#28 prosody_intent_trainable、#29 speaker_embedding、#30 audio_models、#35 snn/processor、#40 vision/generative/encoder——这些是参数共享收口的首要目标。
- **大参数（65% 内存预算下无法整体实例化）**：#12 multimodal 33,637,376、#20 universal 19,426,048、#37 compat 4,803,019、#29 speaker_embedding 1,410,944、#40 1,508,614；须靠注入引用/静态处理，禁止全量 new。
- **未测到下游消费（下游=0，共 8 个）**：#2、#9、#10、#14、#21、#28、#36、#39——按规则 V 单列证据，**不以"无调用"直接删**（见 §十）。
- **#21 unified_neural_network.py 导入即报 `NameError: name 'logging' is not defined`**：又一处 P1049 式模块级 `_logger` 缺顶层 import，列入后续批次修复。

---

## 四、重库导入链与内存增量（[代码事实] + 【判断】）

- **psutil**：清单中无业务孤岛顶层 import psutil（全 0）；psutil 为纯 Python/轻量 C 扩展，常驻增量约数十 MB，**不是内存压力源**。
- **numpy**：多数文件顶层 import（28/42 标 1）。numpy 本身常驻约 30–60MB；真正增量来自**业务持有的 ndarray 缓冲**（如 `audio_models`/`auditory_attention_gate` 的语料数组），而非 import 本身。
- **torch**：41/42 顶层 import（#9 extended 除外）。torch 是最大常驻项（CPU 版基础占用即数百 MB），但**最大风险是张量与模块参数**：大参数组件实例化即把权重张量常驻。故收口策略是"重库/重组件懒加载 + 注入引用 + 隔离子进程探测"，而非简单删 import。
- **【判断】**：对 `nn.Module` 类文件，torch 在类体（`nn.Module`/`Parameter`）结构性必需，无法机械下沉到方法内；可安全懒加载的是 numpy（仅个别辅助方法使用）与可选的 psutil/第三方语料。本批对 model.py 即按此处理（numpy 下沉，torch 保留并诚实说明）。

---

## 五、第一批选型理由（规则 Q，最小可验证）

选 **#1 dream/time/model.py（DreamTimeModel，8549 参数，下游=3 真实消费）** 对应的新收口组件 **dream_reconstruction**：
- 全清单最小、有真实下游消费，内存增量最小，可在当前外部基线下安全运行；
- 旧孤岛方法 `train_sensory_step` 明确违规：内部 `torch.randn` 造 hilbert_stats（规则 R 假数据）+ 独立 `loss.backward()`；
- 复用 P1051 已验证的真实数据链路（tmp/phone_pull 真实语音 + 确定性韵律特征提取），不引入新数据、不加载第三方权重。

---

## 六、第一批改造内容（[代码事实]）

### 6.1 改动文件
1. `src/common/L4_0_engines/cognitive/dream/time/model.py`（修改）：
   - **numpy 懒加载**：移除顶层 `import numpy as np`，下沉到唯一使用点 `_get_psi_stats` 内；
   - **旧孤岛方法收口**：`train_sensory_step` 去掉 `torch.randn`（改为零张量 + 真实 sensory 确定性叠加）、去掉内部 `backward()`（保留带计算图的 loss 由统一引擎反传），保留 DeprecationWarning。
2. `src/common/L4_0_engines/cognitive/dream/time/dream_reconstruction.py`（新增）：
   - `DreamSignalBackbone`：共享单例底层，`(B,1) curiosity → (B,dim)`；
   - `DreamReconstructionHead`：**构造强制注入 backbone（非该类型即 TypeError），禁止各自 new**；含 quality/align 预测头，输出自监督 `dream_loss`，不建优化器、不 backward；
   - `assemble_dream_reconstruction()`：唯一装配入口，backbone 只建一次后注入；`build_head_with_backbone()` 复用同一 backbone 再装配（验证单例共享）。
3. `src/common/L4_0_engines/cognitive/dream/time/dream_reconstruction_trainable.py`（新增）：
   - `DreamReconstructionTrainable(BaseTrainableComponent)`：注入 head，实现标准 `get_component_name()` + `train_step() -> TrainStepResult`；输入缺失走 L8 零损失（与自身参数相连，标 degraded）；无标签、不 backward。
4. 驱动：`tmp/_p1052_batch1.py`（真实数据闭环，不入库为业务代码）。

### 6.2 真实数据（无 randn/模拟/缓存回放）
- 仅用 `tmp/phone_pull` 真实 mp3，ffmpeg 解码为 16k 单声道，取时长 ≥2s 的 32 段；
- 经 P1051 确定性 `ProsodyFeatureExtractor` 得真实特征 `(32,3,100)`；
- `curiosity(32,1)`、`exploration(32,3)` 由真实特征**确定性派生**（绝对活跃度均值 / 各通道时间均值），全程无随机张量。

---

## 七、第一批实测证据（现场实测，[代码事实]）

| 验收项 | 实测结果 |
|--------|---------|
| 真实样本数 | 32（真实 mp3，ffmpeg 解码，无 randn） |
| 真实特征形状 | (32,3,100)，finite=True |
| 总参数量 | **6498**（trainable 张量 12，单 param_group） |
| 单例参数去重 | 两 head 参数张量 raw=24 → **dedup=20**（共享 backbone 只计一次）；head1.backbone is head2.backbone；注入 None 报 TypeError |
| loss 首步 | **0.486742** |
| loss 末步 | **−0.020826**（delta=0.507568，真实单调下降；负值源于设计中的 exploration 奖励项 −curiosity·0.1，quality/align 趋近 1） |
| 总训练步数 | 120（30 epoch × 4 batch） |
| 统一计算图 | 一次前向（train_step）/ 一个 loss / 一次 backward；单 Adam（weight_decay=1e-5），grad_clip=1.0 |
| 唯一保存入口 | 仅经 `save_contract_state_dict`，无 torch.save；model_key=`dream_reconstruction_p1052` |
| 权重非空 | **27,331 字节**：chunk_0000.nshard 26,768 + manifest.json 553 + version.txt 10 |
| 重载推理 | missing=[]、unexpected=[]；quality 形状 (4,)、align 形状 (4,)，finite=True |
| verify | **ok=True，"all 1 chunks verified"** |
| 进程内存峰值 | RSS **0.438GB** |

证据 JSON：`tmp/p1052_batch1_evidence.json`；shard 目录：`data/weights/shards/dream_reconstruction_p1052/`。

---

## 八、65% 内存红线的诚实判定（规则 Q/W，不冒充）

- 启动前系统内存已 **66.2%**（外部其他程序占用，available 10.64GB）；训练全程系统峰值 **66.5%**，仅比启动基线高 **+0.3 个百分点**；本进程 RSS 全程 **0.438GB**。
- 即：**绝对系统占比 >65% 在加载训练前就已成立**，65% 阈值在当前外部负载下结构性不可达，与本批训练无关；本批训练的边际内存占用极小（RSS 0.438GB / 系统 +0.3pct）。
- 结论：**不声称 "<65%" 达标**，如实登记；建议后续以"进程 RSS + 相对系统基线增量"作为训练侧可控口径，绝对系统占比受外部基线支配。若需绝对 <65%，须先关闭外部占用程序（非本任务可代做）。此问题与 P1051（当时外部基线 66.8%、峰值 67.7%、RSS 0.441GB）同源，一并登记未闭合。

---

## 九、回归 pytest 与干净树基线对比

为确认本批未引入回归，做改动树 vs 干净树对照：`git stash` 把唯一的已跟踪改动 model.py 退回 HEAD（新增的两个模块经全 tests 检索确认无任何测试引用，不影响收集），同口径重跑全量。

| 口径 | passed | failed | skipped | 收集错误 |
|------|-------:|-------:|--------:|---------|
| 改动树（本批） | 1988 | 97 | 40 | 2 |
| 干净树（HEAD 基线） | 1988 | 97 | 40 | 2 |

- 两次 97 个失败的**测试名集合经 `Compare-Object` 逐名比对完全一致（IDENTICAL）**，即**本批零新增失败、零回归**；
- 97 个失败与 2 个收集错误均为**预存**：2 个收集错误是源码确缺符号/模块（`compute_abstraction.list_reserved_backends` 不存在；`whole_brain.assembler.checkpoint_loading_mixin` 模块不存在），其余为 config 治理、数据质量、`NameError`、缺 yaml、ModuleNotFound 等环境/历史问题，与本批改动无涉；
- 日志：改动树 `tmp/p1052_pytest.log`、基线 `tmp/p1052_baseline.log`。

---

## 十、规则 V：无消费组件单列证据（不直接删）

下游=0 的 8 个文件，**不以"无调用/孤儿"为由下线**；下线唯一合法理由是被更优实现替代，须逐个给替代证据：

| # | 文件 | 现状 | 待补证据 |
|---|------|------|---------|
| 2 | bridges/trainable/consciousness.py | 133,401 参数，无消费 | 是否被更新的意识桥替代 |
| 9 | hilbert/extended.py | 0 参数，含 opt/bw | 是否被 hilbert 主链替代 |
| 10 | hilbert/matrix_bridge.py | 0 参数 | 桥接是否已被 wiring 取代 |
| 14 | fusion/multimodal_real_data_trainable_component.py | 无参实例化失败 | 真实数据组件的替代实现 |
| 21 | neural/unified_neural_network.py | 导入即 NameError | 先修 logging，再评估替代 |
| 28 | sensory/prosody_intent_trainable.py | 42,100 参数 | 与 prosody_reconstruction 关系 |
| 36 | transformer/complete/training/system.py | 含 opt/bw | 统一引擎是否已覆盖 |
| 39 | vision/dual_camera_learner.py | 0 参数，含 opt/bw | 双摄像头学习的替代路径 |

---

## 十一、后续批次计划与风险

1. **批次切分（按内存，每批先测基线）**：
   - 第二批：#34 synaptic_plasticity（10,002）、#4 graph（16,641）、#7 amygdala（24,843）等小参数、无大依赖组件；
   - 第三批：init 自建底层的 #27/#28/#29/#35/#40，抽共享 AudioEncoder/特征提取单例注入；
   - 大参数 #12/#20/#37：仅做注入引用与静态收口，禁止整体实例化；
   - 无消费 8 个：按 §十 走规则 V 证据流程，不混入口径改造批。
2. **每批硬门禁**：独立 git 提交、py_compile、ruff/pre-commit、单 optimizer、唯一保存入口、回归失败集合与基线一致。
3. **风险**：外部内存基线持续 >65%，绝对口径不可达（§八）；仓库根存在大量非本任务产生的临时文件，本任务只显式暂存自身文件、不删除他者文件。

---

## 十二、关联文档

P1051（最小闭环范式）、P1050（权重存储契约）、P1047/P1048/P1049、P145、P370（旧训练方法接口统一）；规则 Q/R/U/V/W/X/Z；统一索引 `docs/validation/_P系列专项文档统一索引.md`。

---

# 第二批：小参数组收口（synaptic_plasticity + graph）

> **状态（2026-11-28 续）**：按 §十一 顺序先做小参数组，本批收口 **2 个孤岛——#34 synaptic_plasticity、#4 graph**，均在真实语音上跑通单图单 Adam 闭环，loss 真实下降、共享单例注入、权重唯一经 weight_save_contract 落 .nshard、重载形状正确、verify=True。**本批系统内存峰值 62.7%（<65% 绝对口径达标），进程 RSS 0.428GB。** #7 amygdala 已有标准 `train_step` 且 numpy 用途广、改动风险高，本批不硬塞，留待后续批次。
> **作者/生成方式/工具来源**：沿用文首署名（豆包 Doubao · OrganizeAgent；AI 生成；模型版本不可见不编造；`.venv` Python 3.10.10 / torch 2.14.1+XPU 强制 CPU；ffmpeg；psutil；ruff 来自 analysis_env）。

## 十三、第二批选型与边界（规则 Q，不硬塞）

- 候选小参数组件实测：#34 synaptic_plasticity 10,002、#4 graph 16,641、#7 amygdala 24,843。
- 读源码后判定：
  - **synaptic_plasticity.py**：当前文件其实**没有**独立训练循环/优化器/backward（P360 标记偏陈旧），`torch.randn` 仅用于权重初始化（允许，非数据）；缺自监督目标，本批为其定义稳态可塑性目标并接入闭环；
  - **graph.py**：`train_sensory_step` 含**两处 `torch.randn`（node_feats/target）+ 独立 backward**，是明确规则 R 违规，须收口；
  - **amygdala.py**：已实现标准 `train_step → train_step_unified`（经 TrainableMixin），仅遗留 `train_step_legacy` 的 randn target；numpy 用于 anchors/evaluate/normalize 等多处，机械懒加载风险高，本批不纳入。
- 故本批 = 2 个干净闭环，数量按内存/参数实测定，不硬塞。

## 十四、第二批改造内容（[代码事实]）

1. `src/common/L4_1_models/cognitive/engine/graph.py`（修改）：
   - **numpy 懒加载**：移除顶层 `import numpy as np`，加 `from __future__ import annotations` 让 `np.ndarray` 注解惰性化，numpy 下沉到 `get_metrics/hits/pagerank` 三个实际使用点；
   - **旧孤岛方法收口**：`train_sensory_step` 去两处 `torch.randn`（改零张量 + 真实 sensory 确定性派生）、去 `backward`（`torch.no_grad` 内确定性前向），`self.eval()` 不更新参数，保留 DeprecationWarning。
2. `src/common/L4_1_models/snn/learning/synaptic_reconstruction.py`（新增）：
   - `PlasticitySignalBackbone`：共享单例，真实特征 `(B,3,T)` 经时间自适应池化 + 共享 Linear + `sigmoid>0.5` 确定性阈值 → 二值 pre/post 脉冲（无 randn）；
   - `SynapticPlasticityHead`：**构造强制注入 backbone + SynapticPlasticityController（类型不符/None 即 TypeError）**，输出自监督稳态损失（STDP 新权重相对当前权重的 stability + 0.01·magnitude），不建优化器、不 backward；
   - `assemble_synaptic_reconstruction()`：backbone 与 controller 各建一次注入；`build_head_with_backbone()` 验证单例共享。
3. `src/common/L4_1_models/snn/learning/synaptic_reconstruction_trainable.py`（新增）：
   - `SynapticPlasticityTrainable(BaseTrainableComponent)`：注入 head，标准 `train_step -> TrainStepResult`，缺失输入走与自身参数相连的零损失（degraded）。
4. `src/common/L4_1_models/cognitive/engine/graph_reconstruction.py`（新增）：
   - `GraphSignalBackbone`：共享单例，真实特征时间均值 → Linear/Tanh → 节点特征 `(B,emb)`；
   - `GraphReconstructionHead`：**强制注入 backbone + GraphEngine（否则 TypeError）**，节点经 GraphEngine 投影后由 decoder 解码回 `(B,3)`，对真实特征时间均值做 MSE 自监督重构，不 backward；
   - `assemble_graph_reconstruction()`：backbone 与 GraphEngine（embedding_dim=32）各建一次注入。
5. `src/common/L4_1_models/cognitive/engine/graph_reconstruction_trainable.py`（新增）：
   - `GraphReconstructionTrainable(BaseTrainableComponent)`：注入 head，标准 `train_step`，缺失降级。
6. 驱动：`tmp/_p1052_batch2.py`（真实数据，不入库）。

## 十五、第二批实测证据（现场实测，[代码事实]）

| 验收项 | synaptic_plasticity | graph |
|--------|--------------------|-------|
| 真实样本 | 32 段真实 mp3（ffmpeg，无 randn） | 同左 |
| 真实特征 | (32,3,100) finite | 同左 |
| 总参数量 | **386**（trainable 张量 7） | **1,316**（trainable 张量 8） |
| 单例参数去重 | 两 head 参数张量 raw=14 → **dedup=7** | 两 head raw=16 → **dedup=10** |
| 注入 None | TypeError（backbone/controller 强制非 None） | TypeError（backbone/GraphEngine 强制非 None） |
| loss 首步 | **0.002097** | **0.062896** |
| loss 末步 | **0.001564**（delta=0.000532，真实下降） | **0.000739**（delta=0.062157，真实下降） |
| 训练步数 | 120（30 epoch × 4 batch） | 120 |
| 计算图/优化器 | 一次前向/一个 loss/一次 backward；单 Adam 单 param_group（wd=1e-5，grad_clip=1.0） | 同左 |
| 保存入口 | 仅 `save_contract_state_dict`，无 torch.save | 同左 |
| 权重字节 | **2,528**：chunk 1,971 + manifest 547 + version 10 | **6,385**：chunk 5,824 + manifest 551 + version 10 |
| 重载 | missing=[]/unexpected=[]；mean_weight 标量形状 ()，finite | missing=[]/unexpected=[]；recon 形状 (4,3)，finite |
| verify | **ok=True，"all 1 chunks verified"** | **ok=True，"all 1 chunks verified"** |

证据 JSON：`tmp/p1052_batch2_evidence.json`；shard 目录：`data/weights/shards/synaptic_plasticity_p1052b2/`、`data/weights/shards/graph_reconstruction_p1052b2/`（均 git ignore，不入库）。

## 十六、第二批内存（65% 口径，本批达标）

- 启动系统基线 **62.6%**（available 11.77GB），全程系统峰值 **62.7%**（边际仅 +0.1pct），进程 RSS 峰值 **0.428GB**；
- **系统峰值 62.7% < 65%，本批绝对口径达标**（与第一批受外部基线顶破不同，本批基线本身低于 65%）。

## 十七、第二批回归 pytest（改动树 vs 干净树逐名对比，零回归）

| 口径 | passed | failed | skipped | 收集错误 |
|------|-------:|-------:|--------:|---------|
| 改动树（本批） | 1988 | 97 | 40 | 2 |
| 干净树（stash graph.py + 移出 4 个新文件） | 1988 | 97 | 40 | 2 |

- 两次 97 个失败测试名集合经 `Compare-Object` 逐名比对**无任何差异（IDENTICAL_ZERO_REGRESSION）**，即本批零新增失败、零回归；
- 97 失败 + 2 收集错误均为预存（同 §九），与本批改动无涉；
- 日志：`tmp/p1052b2_pytest_changed.txt`、`tmp/p1052b2_pytest_clean.txt`；失败名 `tmp/p1052b2_changed_failnames.txt`、`tmp/p1052b2_clean_failnames.txt`。

## 十八、第二批后续

- 累计收口 3/42（第一批 dream + 本批 synaptic、graph）；
- 下一批：#7 amygdala 的 legacy randn 收口（小范围）或转入 init 自建底层组（#27/#28/#29/#35/#40，抽共享单例）；大参数 #12/#20/#37 仅注入引用/静态收口；零消费 8 个仍按 §十 规则 V 单列不删。

---

# 第三批：amygdala 情绪自监督闭环（emotion_reconstruction）

> **状态（2026-11-28 续）**：按指令优先做 amygdala legacy 小范围收口。本批收口 **1 个孤岛——#7 amygdala（24,843）**，新建 emotion_reconstruction 闭环（共享 backbone + 注入唯一 amygdala），并把 legacy randn/backward 收口为确定性废弃 shim。真实语音上 loss 真实下降、权重唯一经 weight_save_contract 落 .nshard、重载形状正确、verify=True。**系统内存峰值 60.3%（<65% 达标），进程 RSS 0.427GB。** numpy 在 amygdala 用于 anchors/evaluate/normalize 等多处，机械懒加载风险高，本批保留不动（仅 torch 结构性必需 + numpy 广泛使用，符合"可安全懒加载才下沉"）。
> **作者/生成方式/工具来源**：沿用文首署名（豆包 Doubao · OrganizeAgent；AI 生成；模型版本不可见不编造；`.venv` Python 3.10.10 / torch 2.14.1+XPU 强制 CPU；ffmpeg；psutil；ruff 来自 analysis_env）。

## 十九、第三批选型与边界（规则 Q，不硬塞）

- 读 amygdala 源码确认：标准 `train_step → train_step_unified`（Mixin）已是干净自监督（统计派生 VAD 目标，无 randn）；唯一违规残留是 `train_step_legacy` 的 `torch.randn` 目标（旧 line 314）+ 条件性内部 backward。
- amygdala 无天然"多 head 共享底层"结构，为给出非平凡去重证据并在真实 phone_pull 上驱动，新建 emotion_reconstruction：共享 EmotionSignalBackbone + 注入唯一 AmygdalaEmotionModule，两 head 共享同一底层。
- prosody_intent（#27/#28）体量与改动面更大，留到下一批；本批 1 个组件，按改动风险实测定，不硬塞。

## 二十、第三批改造内容（[代码事实]）

1. `src/common/L4_1_models/emotion/amygdala.py`（修改）：
   - `train_step_legacy` 去 `torch.randn`（目标改由输入统计确定性派生：tanh 均值/sigmoid 标准差/tanh 极差），并移除内部 optimizer/backward 块，成为无 randn/无 backward 的确定性废弃 shim（保留 DeprecationWarning）；
   - 其余 randn（`_init_anchors` 的 numpy RandomState 锚点初始化、不可达 `get_state` 死代码）属权重初始化/死代码，非数据 randn，保留。
2. `src/common/L4_1_models/emotion/emotion_reconstruction.py`（新增）：
   - `EmotionSignalBackbone`：共享单例，真实特征 `(B,3,T)` 时间均值 → Linear/Tanh → `(B,dim=32)`；
   - `EmotionReconstructionHead`：**构造强制注入 backbone + AmygdalaEmotionModule（类型不符/None 即 TypeError）**，amygdala 前向输出 VAD（P587 自动末维对齐），对真实特征统计确定性派生的 VAD 目标做 MSE，不建优化器、不 backward；
   - `assemble_emotion_reconstruction()`：backbone 与 amygdala 各建一次注入；`build_head_with_backbone()` 验证单例共享。
3. `src/common/L4_1_models/emotion/emotion_reconstruction_trainable.py`（新增）：
   - `EmotionReconstructionTrainable(BaseTrainableComponent)`：注入 head，标准 `train_step -> TrainStepResult`，缺失输入走与自身参数相连的零损失（degraded）。
4. 驱动：`tmp/_p1052_batch3.py`（真实数据，不入库）。

## 二十一、第三批实测证据（现场实测，[代码事实]）

| 验收项 | 实测结果 |
|--------|---------|
| 真实样本 | 32 段真实 mp3（ffmpeg，无 randn），特征 (32,3,100) finite |
| 总参数量 | **24,971**（amygdala 24,843 + 共享 backbone；trainable 张量 26） |
| 单例参数去重 | 两 head 参数张量 raw=52 → **dedup=26**；head.backbone/amygdala `is` 同一实例；注入 None 报 TypeError |
| loss 首步 | **0.124290** |
| loss 末步 | **0.000652**（delta=0.123638，真实单调下降） |
| 训练步数 | 120（30 epoch × 4 batch） |
| 计算图/优化器 | 一次前向/一个 loss/一次 backward；单 Adam 单 param_group（wd=1e-5，grad_clip=1.0） |
| 保存入口 | 仅 `save_contract_state_dict`，无 torch.save；model_key=`emotion_reconstruction_p1052b3` |
| 权重字节 | **138,397 字节**（.nshard + manifest + version） |
| 重载 | missing=[]/unexpected=[]；vad 形状 (4,3)，finite |
| verify | **ok=True，"all 1 chunks verified"** |
| 进程内存峰值 | RSS **0.427GB** |

证据 JSON：`tmp/p1052_batch3_evidence.json`；shard 目录：`data/weights/shards/emotion_reconstruction_p1052b3/`（git ignore，不入库）。

## 二十二、第三批内存（65% 口径达标）

- 启动基线 **60.1%**（available 12.54GB），全程系统峰值 **60.3%**（边际 +0.2pct），进程 RSS **0.427GB**；
- **系统峰值 60.3% < 65%，绝对口径达标。**

## 二十三、第三批回归 pytest（改动树 vs 干净树，零回归）

| 口径 | passed | failed | skipped | 收集错误 |
|------|-------:|-------:|--------:|---------|
| 改动树（本批） | 1988 | 97 | 40 | 2 |
| 干净树（stash amygdala.py + 移出 2 个新文件） | 1988 | 97 | 40 | 2 |

- 两次 97 个失败测试名集合经 `Compare-Object` 逐名比对**无差异（IDENTICAL_ZERO_REGRESSION）**，本批零新增失败、零回归；97 失败 + 2 收集错误均为预存（同 §九）。
- 日志：`tmp/p1052b3_pytest_changed.txt`、`tmp/p1052b3_pytest_clean.txt`；失败名 `tmp/p1052b3_changed_failnames.txt`、`tmp/p1052b3_clean_failnames.txt`。

## 二十四、第三批后续

- 累计收口 **4/42**（dream、synaptic、graph、amygdala）；
- 下一批转入 init 自建底层组（#27/#28 prosody_intent、#29 speaker_embedding、#35 snn/processor、#40 vision encoder），抽共享 AudioEncoder/特征提取单例注入；大参数 #12/#20/#37 仅注入引用/静态收口；零消费 8 个仍按 §十 规则 V 单列不删。


---

## 二十五、第四批目标与边界（init 自建底层组 + 全模态参数对接）

本批核心回答用户问题：**统一计算图 / 单优化器 / 共享参数之后，到底能去重多少？** 全部数字以隔离子进程与闭环脚本现场实测，禁止凭空给数。

- 范围：先对 init 自建组（#27/#28 prosody_intent、#29 speaker_embedding、#30 audio_models、#35 snn/processor、#40 vision encoder）做跨模态去重盘点，再落地可在真实数据闭环、低内存风险的单例收口；
- 大参数（#12 multimodal 33.6M、#20 universal 19.4M、#37 compat 4.8M、#40 vision 0.75M、#29 speaker 1.41M）在 65% 预算下**只注入引用、不整体实例化**，本批不硬塞；
- 沿用全部已验证约束：共享单例（注入 None/错误类型报错）、重库懒加载、单图单 Adam 单 param_group、真实 tmp/phone_pull 禁 randn、唯一 weight_save_contract 保存、内存如实登记、独立提交过 pre-commit/py_compile/ruff、改动树 vs 干净树 pytest 逐名对比。

## 二十六、init 自建组跨模态去重盘点（隔离子进程实测）

每个目标类在**独立子进程**无参实例化（torch 仅在该子进程导入、退出即释放），实测总参数量与参数张量数，结果落 `tmp/p1052b4_inventory.json`：

| 组件（类） | 总参数量 | 参数张量数 | 重复形态（读源码实测） |
|---|---:|---:|---|
| ProsodyIntentHead（#27） | 42,100 | 16 | `__init__` 自建 conv/head；与 #28 是同一 head 的包装关系 |
| ProsodyIntentTrainableComponent（#28） | 42,100 | 16 | 内含同一 ProsodyIntentHead；train_step 依赖 labels，真实 phone_pull 无标签 |
| SpeakerEmbeddingExtractor（#29） | 1,410,944 | 16 | 已支持 `audio_encoder` 注入；None 时自建 AudioEncoder；独立 trainer 含 torch.save |
| SNNProcessor（#35） | 127,562（自定义 parameters 口径，见 §二十七） | 16 | 同一控制器类被 new 两次（synaptic_plasticity + stdp_learning） |
| GenerativeVisionEncoder（#40） | 754,307 | 33 | 视觉模态，需 64×64 真实图像；phone_pull 无真实图像，本批不硬跑闭环 |

**跨模态可去重判定：**
- 可抽单例：#35 同一 SynapticPlasticityController 类的两个实例（实测 `same_object=False`，各 10,002 参数/3 张量，合计 20,004/6）；#27/#28 同一 42,100 参数 head 的包装关系；
- 只注入不整体实例化：#29 内含的 AudioEncoder（约 50 万级，含 conv 三层 + GroupNorm + SER 三头）、#12/#20/#37 大矩阵、#40 视觉编码器——在 65% 预算下由装配器建一次、跨模态注入引用；
- 数据口径限制：#28 依赖标签、#40 依赖真实图像，本批真实数据只有 phone_pull 音频，故这两者本批只做盘点/结构对接，不构造无米之炊的闭环（不造标签、不造图像）。

## 二十七、SNN 处理器重复控制器收口（state_dict 口径，关键技术细节）

读源码 + 实测发现一个必须讲清的口径问题：

1. `SNNProcessor` 重写了 `parameters()`/`named_parameters()`，**只 yield spiking_models 三个任务模型**（vision/temporal/generic），控制器与 pulse_encoder 本就不计入该口径——所以仅看 `parameters()` 永远是 127,562，无法反映控制器去重；
2. 控制器在 `__init__` 被注册两次：`synaptic_plasticity = SynapticPlasticityController()` 与 `stdp_learning = STDPLearning()`，而 `STDPLearning` 是同一类的模块尾别名（`stdp_learning` 在 processor 内从不被调用，是纯重复）；
3. 默认 `state_dict()` 直接遍历 `_modules`、**不按对象去重**：即使把两个名字指向同一对象，仍会按两个前缀各持久化一份（实测 26 张量/164,142）。

**收口做法（已落地）：**
- 新增构造参数 `synaptic_controller`：传入则用、`None` 才自建，非控制器对象抛 `TypeError`；
- `stdp_learning` 改用 `object.__setattr__` 存为**普通引用、不进 `_modules`**，属性仍可访问且与 `synaptic_plasticity` 同一实例，但 `state_dict` 只持久化一份；
- 实测 state_dict：收口前 26 张量/164,142 参数 → 收口后 **23 张量/154,140 参数，移除 3 张量/10,002 参数**；
- 注入式装配复核：注入的控制器与两个属性均同一实例；错误类型注入抛 `TypeError`。

## 二十八、snn_processor_reconstruction 单例闭环（真实数据）

新增 `src/common/L4_1_models/snn/snn_processor_reconstruction.py`（+ `_trainable.py`），沿用 dream/synaptic 已验证范式：

- 共享 `PlasticitySignalBackbone`（真实韵律特征 → 确定性二值脉冲，sigmoid>0.5 阈值，无 randn）与共享 `SynapticPlasticityController` 由装配器各建一次；
- 两个角色头（synaptic_plasticity / stdp_learning）**强制注入同一 backbone+controller**，构造对 None/错误类型抛 `TypeError`；容器校验两角色确实共享同一实例；
- 一次前向得两角色损失，等权平均为**单个汇总 loss**、外部一次 backward；全部可训练参数进**单个 Adam、单 param_group**（wd=1e-5，grad_clip=1.0）；
- 保存唯一走 `save_contract_state_dict`（model_key=`snn_processor_reconstruction_p1052b4`），无 torch.save。

| 项目 | 实测值 |
|---|---|
| 总参数量 / 可训练张量 | 10,802 / 7 |
| loss 首步 | **0.002104** |
| loss 末步 | **0.001604**（delta=0.000500，真实下降） |
| 训练步数 | 120（30 epoch × 4 batch） |
| 权重字节 | **131,639 字节**（chunk 131,059 + manifest 570 + version 10） |
| 重载 | missing=[]/unexpected=[]，finite=True |
| verify | **ok=True，"all 1 chunks verified"** |
| 进程 RSS 峰值 | **0.461GB** |

## 二十九、第四批去重量化表（全部实测，非估算）

**闭环组件（snn_processor_reconstruction，n=100）：**

| 口径 | 参数张量数 | 总参数量 |
|---|---:|---:|
| 去重前（两角色各自 new backbone+controller） | 14 | 21,604 |
| 去重后（共享单例） | 7 | 10,802 |
| **去重** | **−7（−50.0%）** | **−10,802（−50.0%）** |

**SNNProcessor 结构收口（state_dict 持久化口径）：**

| 口径 | state_dict 张量 | numel |
|---|---:|---:|
| 收口前（两个独立控制器） | 26 | 164,142 |
| 收口后（单例 + 普通别名） | 23 | 154,140 |
| **去重** | **−3** | **−10,002** |

> 说明：本批真实数据闭环只落地 1 个组件（#35），其余 init 自建成员或受标签/图像数据口径限制（#28/#40）、或属大参数只注入不整体实例化（#29/#12/#20/#37）。去重比例按实测给，不为凑数硬塞。

## 三十、第四批内存（65% 口径达标）

- 启动基线 **56.0%**（available 13.84GB），全程系统峰值 **56.1%**（边际 +0.1pct），进程 RSS **0.461GB**；
- **系统峰值 56.1% < 65%，绝对口径达标。**

## 三十一、第四批回归 pytest（改动树 vs 干净树，零回归）

| 口径 | passed | failed | skipped | 收集错误 |
|---:|---:|---:|---:|---:|
| 改动树（本批） | 1988 | 97 | 40 | 2 |
| 干净树（stash processor.py + 移出两个新文件） | 1988 | 97 | 40 | 2 |

- 两次 97 个失败测试名集合经 `Compare-Object` 逐名比对**无差异（IDENTICAL_ZERO_REGRESSION）**，本批零新增失败、零回归；97 失败 + 2 收集错误均为预存（同 §九）；
- 日志：`tmp/p1052b4_pytest_changed.txt`、`tmp/p1052b4_pytest_clean.txt`；失败名 `tmp/p1052b4_changed_failnames.txt`、`tmp/p1052b4_clean_failnames.txt`。

## 三十二、计数口径澄清与第四批后续

- **计数纠错（规则 Q）**：§关键画像旧文写"init 自建=1，共 7 个"但仅枚举 6 个编号（#27/#28/#29/#30/#35/#40）。经复核，盘点 JSON 的 `init_selfbuild` 对 42 项均非空（每个孤岛 `__init__` 都自建点东西，非区分标志）；按"自建可共享底层"人工圈定的 init 自建组**实为 6 个文件，"7 个"是笔误**，本批以 6 为准。
- 累计收口 **5/42**（dream、synaptic、graph、amygdala、snn_processor）；
- 后续：#29 speaker 的 AudioEncoder 强制注入对接（需把条件自建改为 None 报错）、#28 无标签自监督口径、#40 待真实图像；大参数 #12/#20/#37 继续只注入引用；零消费 8 个仍按规则 V 单列不删。


---

## 三十三、第五批目标与边界（剩余 init 自建组 + 业务孤岛，按真实数据实测定）

本批不预设数量，按真实数据可得性、内存与改动风险实测定目标，不硬塞、不造无米之炊：

- **#28 prosody_intent（需标签）、#40 vision（需真实图像）**：phone_pull 缺标签/缺真实图像，分类 cross_entropy 与图像口径不硬跑；#28 与 #27 是同一 42,100 参数 head 的包装关系，可在真实音频上做**无标签自监督重构**（确定性派生目标码），故本批沿 #27 思路落地；
- 其余可在 tmp/phone_pull 真实 mp3 驱动的孤岛优先打通；#8 consciousness_space（complex128 + 64×64 密度矩阵/幺正演化，CPU 计算重、17,031 参数、41 个下游消费）本批评估后判定风险高、不硬跑闭环，留待后续；
- 沿用全部已验证约束：共享单例（注入 None/错误类型 TypeError）、object.__setattr__ 处理别名、state_dict 持久化口径去重、numpy 懒加载、单图单 Adam 单 param_group、真实数据禁 randn、唯一 weight_save_contract 保存禁 torch.save、内存如实登记、独立提交过 pre-commit/py_compile/ruff、改动树 vs 干净树 pytest 逐名对比零回归、续写 P1052 不新占号。

## 三十四、第五批改造内容（[代码事实]）

1. `src/common/L4_1_models/sensory/prosody_intent_reconstruction.py`（新增）：
   - `ProsodyReconstructionBackbone`（共享单例）：与 ProsodyIntentHead 同构的 conv 路径（3→64 三层 Conv1d + BN + AdaptiveAvgPool）产出韵律潜变量 `(B,64)`；`code_enc` 由真实 `(B,3,T)` 时间均值经 Linear + sigmoid>0.5 **确定性**派生二值目标码 `(B,K=20)`，无 randn/无标签；
   - `ProsodyIntentReconstructionHead`：**构造强制注入 backbone（None/错误类型即 TypeError）**，自带仅 head 级 Linear(64,20) 分类器，对目标码做 BCE（+0.01 幅度正则），不建优化器、不 backward；
   - `ProsodyIntentReconstruction` 容器：校验两 head 共享同一 backbone（否则 ValueError），两 head 损失等权平均为单个 loss；`assemble_prosody_intent_reconstruction()` 为唯一装配入口；`measure_dedup()` 实测去重前后张量/参数。
2. `src/common/L4_1_models/sensory/prosody_intent_reconstruction_trainable.py`（新增）：
   - `ProsodyIntentReconstructionTrainable(BaseTrainableComponent)`：注入容器，标准 `train_step -> TrainStepResult`，缺失/形状错误输入走与自身参数相连的零损失（degraded）。
3. `src/common/L4_1_models/sensory/prosody_intent.py`（修改）：
   - **删除未使用的 `from ...audio_models import AudioEncoder`**（全文无引用，砍掉冗余重导入链）；
   - 独立 `train_prosody_intent`（原 TTS 合成语料 + 自带 Adam + loss.backward + torch.save）整段替换为**废弃 stub**：DeprecationWarning + RuntimeError，指向新自监督入口与 weight_save_contract；该函数仅被本文件 `__main__` 调用，无外部消费，收口安全。
4. 驱动：`tmp/_p1052_batch5.py`（真实数据，不入库）。

## 三十五、第五批实测证据（现场实测，[代码事实]）

| 验收项 | 实测结果 |
|--------|---------|
| 真实样本 | 32 段真实 mp3（ffmpeg，无 randn），特征 (32,3,100) finite |
| 总参数量 | **36,856**（trainable 张量 16） |
| 单例参数去重 | 两 head 参数张量 raw=28 → **dedup=16**；head.backbone `is` 同一实例；注入 None/错误类型报 TypeError；两 head 不共享 backbone 容器报 ValueError |
| loss 首步 | **0.699459** |
| loss 末步 | **0.167394**（delta=0.532066，真实下降） |
| 训练步数 | 120（30 epoch × 4 batch） |
| 计算图/优化器 | 一次前向/一个 loss/一次 backward；单 Adam 单 param_group（wd=1e-5，grad_clip=1.0） |
| 保存入口 | 仅 `save_contract_state_dict`，无 torch.save；model_key=`prosody_intent_reconstruction_p1052b5` |
| 权重字节 | **429,715 字节**（.nshard + manifest + version） |
| 重载 | missing=[]/unexpected=[]；finite=True |
| verify | **ok=True，"all 1 chunks verified"** |
| 进程内存峰值 | RSS **0.443GB** |

证据 JSON：`tmp/p1052_batch5_evidence.json`；shard 目录：`data/weights/shards/prosody_intent_reconstruction_p1052b5/`（git ignore，不入库）。

## 三十六、第五批去重量化表（全部实测，非估算）

| 口径 | 参数张量数 | 总参数量 |
|---|---:|---:|
| 去重前（两 head 各自 new backbone + 分类器） | 28 | 71,112 |
| 去重后（共享单例 backbone） | 16 | 36,856 |
| **去重** | **−12（−42.9%）** | **−34,256（−48.2%）** |

> 说明：去重收益主要来自共享 conv backbone（含 BatchNorm 与 code_enc）；head 级分类器两 head 各自保留（不同预测头）。本批只落地 1 个真实闭环组件 + 1 个独立 trainer 收口，#8 因 complex128 CPU 风险、#40 因缺真实图像本批不硬跑，按规则 Q 如实说明。

## 三十七、第五批内存（65% 口径达标，基线偏高如实登记）

- 启动基线 **64.0%**（available 11.32GB），全程系统峰值 **64.1%**（边际 +0.1pct），进程 RSS **0.443GB**；
- **系统峰值 64.1% < 65%，绝对口径达标**；但启动基线已 64.0%、距 65% 仅 1.0pct，余量主要由外部进程支配，本批边际占用极小，如实登记。

## 三十八、第五批回归 pytest（改动树 vs 干净树，零回归）

| 口径 | passed | failed | skipped | 收集错误 |
|---:|---:|---:|---:|---:|
| 改动树（本批） | 1988 | 97 | 40 | 2 |
| 干净树（HEAD=e96a8a03 基线，第四批已固化） | 1988 | 97 | 40 | 2 |

- 改动树全量 671.17s（11:11）；两次 97 个失败测试**节点 ID 集合**经剥离 " - 原因" 后缀、`Compare-Object` 逐名比对**无差异（IDENTICAL_ZERO_REGRESSION，97 名）**，本批零新增失败、零回归；97 失败 + 2 收集错误均为预存（同 §九）；
- 日志：`tmp/p1052b5_pytest_changed.txt`；失败名 `tmp/p1052b5_changed_failnames.txt`；干净基线 `tmp/p1052b4_clean_failnames.txt`（含原因后缀，节点 ID 口径一致）。

## 三十九、第五批收口清单与累计

- **本批收口清单：**
  1. 新增真实闭环组件 `prosody_intent_reconstruction`（36,856 参数，无标签自监督 BCE，真实 phone_pull 32 段）；
  2. 独立 trainer `train_prosody_intent`（TTS 合成 + 自带 Adam/backward/torch.save）收口为废弃 stub；
  3. 删除 prosody_intent.py 未使用的 AudioEncoder 重导入（砍冗余 import 链）。
- **累计收口 6/42**：dream_reconstruction、synaptic_plasticity、graph_reconstruction、emotion_reconstruction、snn_processor_reconstruction、prosody_intent_reconstruction（其中 graph/synaptic 同批、本批 prosody 1 个新闭环 + 1 个独立 trainer 收口）。
- **后续（按真实数据/风险实测定，不硬塞）：**
  - #8 consciousness_space：complex128 + 64×64 密度矩阵 CPU 重、41 个下游消费最高，需先评估降精度/小规模口径再决定闭环；
  - #29 speaker：AudioEncoder 强制注入对接（条件自建改 None 报错），属大参数只注入；
  - #40 vision：待真实图像，phone_pull 无图像前只做结构对接；
  - #21 模块级 Level NameError、零消费 8 个按规则 V 单列不删；大参数 #12/#20/#37 继续只注入引用。


---

## 四十、第六批目标与边界（小参数 + 真实下游，按实测定）

本批按真实数据可得性、参数规模、下游消费与改动风险实测定，不硬塞：

- 从盘点中选**未收口、参数最小且有真实下游消费**的业务孤岛：neurotransmitter_systems（5 系统，盘点 31,613 参数、8 个下游文件，bw=1）；
- #8 consciousness_space（complex128 + 64×64 密度矩阵，CPU 重、41 下游）本批仍不硬跑，需先评估降精度/控单次计算量；#40 vision 缺真实图像、#29 speaker 大参数，只做结构/引用口径；
- 顺手修复 #21 unified_neural_network 模块级 NameError（补 `import logging`）；零消费 8 个按规则 V 单列不删；
- 沿用全部已验证约束：共享单例（注入 None/错误类型 TypeError）、state_dict 持久化口径实测去重、单图单 Adam 单 param_group、真实数据禁 randn、唯一 weight_save_contract 保存禁 torch.save、内存如实登记、独立提交过 pre-commit/py_compile/ruff、改动树 vs 干净树 pytest 逐名对比零回归、续写 P1052 不新占号。

## 四十一、第六批改造内容（[代码事实]）

1. `src/common/L4_1_models/neural/neurotransmitter_systems.py`（修改）：
   - 枕叶 `OccipitalVisualCortex.train_sensory_step` 移除本文件**最后一个** `loss.backward()`（原 line 873），并补齐 `'loss'` 张量键（与其余四个系统一致，返回保留计算图的 tensor loss，由统一引擎一次 backward）；
   - 至此全文件无 `.backward()`/`torch.save`/独立 optimizer；`synaptic_weights` 的 `torch.randn` 属权重初始化（非数据 randn），保留；numpy 在五个系统 forward 中结构性使用，保留顶层导入。
2. `src/common/L4_1_models/neural/neurotransmitter_reconstruction.py`（新增）：
   - `NeurotransmitterSignalBackbone`（共享单例）：真实 `(B,3,T)` 时间均值 → Linear(3,32)/Tanh 调质潜变量；`code_enc` Linear(3,16)+sigmoid>0.5 **确定性**派生二值调质目标码，无 randn/无标签；
   - `NeurotransmitterReconstructionHead`：**构造强制注入 backbone（None/错误类型 TypeError）**，role 级 Linear(32,16) 预测调质码，BCE（+0.01 幅度正则），不建优化器、不 backward；
   - 容器校验两 role 头共享同一 backbone（否则 ValueError），等权平均单个 loss；`assemble_*` 唯一装配入口；`measure_dedup` 实测去重。
3. `src/common/L4_1_models/neural/neurotransmitter_reconstruction_trainable.py`（新增）：
   - `NeurotransmitterReconstructionTrainable(BaseTrainableComponent)`：注入容器，标准 `train_step -> TrainStepResult`，缺失/形状错误输入走与自身参数相连的零损失（degraded）。
4. `src/common/L4_1_models/neural/unified_neural_network.py`（修改）：
   - 补 `import logging`，修复 `_logger = logging.getLogger(__name__)` 的模块级 NameError（原导入即报错）。
5. 驱动：`tmp/_p1052_batch6.py`（真实数据，不入库）。

## 四十二、第六批实测证据（现场实测，[代码事实]）

| 验收项 | 实测结果 |
|--------|---------|
| 真实样本 | 32 段真实 mp3（ffmpeg，无 randn），特征 (32,3,100) finite |
| 总参数量 | **1,248**（trainable 张量 8） |
| 单例参数去重 | 两 role 头参数张量 raw=12 → **dedup=8**；head.backbone `is` 同一实例；注入 None/错误类型 TypeError；不共享 backbone 容器 ValueError |
| loss 首步 | **0.672133** |
| loss 末步 | **0.212755**（delta=0.459377，真实下降） |
| 训练步数 | 120（30 epoch × 4 batch） |
| 计算图/优化器 | 一次前向/一个 loss/一次 backward；单 Adam 单 param_group（wd=1e-5，grad_clip=1.0） |
| 保存入口 | 仅 `save_contract_state_dict`，无 torch.save；model_key=`neurotransmitter_reconstruction_p1052b6` |
| 权重字节 | **8,272 字节**（.nshard + manifest + version） |
| 重载 | missing=[]/unexpected=[]；finite=True |
| verify | **ok=True，"all 1 chunks verified"** |
| 进程内存峰值 | RSS **0.436GB** |

证据 JSON：`tmp/p1052_batch6_evidence.json`；shard 目录：`data/weights/shards/neurotransmitter_reconstruction_p1052b6/`（git ignore，不入库）。

## 四十三、第六批去重量化表（全部实测，非估算）

| 口径 | 参数张量数 | 总参数量 |
|---|---:|---:|
| 去重前（两 role 头各自 new backbone + 分类器） | 12 | 1,440 |
| 去重后（共享单例 backbone） | 8 | 1,248 |
| **去重** | **−4（−33.3%）** | **−192（−13.3%）** |

> 说明：本组件刻意保持小体量（latent 32、code 16），去重收益来自共享 encoder+code_enc（一个 backbone 192 参数/4 张量）；role 级分类器两 head 各自保留。本批另含枕叶 backward 收口与 #21 NameError 修复两个结构项，#8/#40/#29 按数据/风险口径不硬跑，如实说明。

## 四十四、第六批内存（65% 口径达标）

- 启动基线 **55.9%**（available 13.86GB），全程系统峰值 **56.2%**（边际 +0.3pct），进程 RSS **0.436GB**；
- **系统峰值 56.2% < 65%，绝对口径达标。**


---

# 有效性检验专章（[P1052-有效性] 区分"活着"与"有效"）

## 四十五、检验口径与数据（真实数据，固定种子，禁 randn）

- 目标：对 7 个已收口重构模块（prosody_reconstruction、dream、synaptic、graph、emotion、snn_processor、prosody_intent）补做有效性检验，回答"真泛化/真有用"还是"只在训练集把 loss 降下去"。
- 数据：仅 tmp/phone_pull 真实 32 段 mp3（ffmpeg，确定性特征 (32,3,100)）；固定种子 seed=2026，按 70/30 切 **22 训练 / 10 留出**（样本极少，结论口径已注明）；只在训练集训练（30 epoch，单 Adam 单 param_group）。
- 三项检验：
  1. held-out 泛化：训练/留出首末 loss，看留出是否同步下降；
  2. 反塌缩：MSE 看输出/目标方差比，稳定性看输出跨样本方差（数据响应），BCE 看正负预测比例与预测熵；
  3. 平凡基线：MSE 用训练目标均值常数、BCE 用训练正类频率常数偏置、稳定性用未训练留出损失、dream 用恒 1 饱和地板；只有留出 loss 显著（≥10%）低于基线才算有信息量。
- 判定规则：三项全过才标"有效"，否则"活着"并注明卡点。检验脚本 `tmp/_p1052_validation.py`，证据 `tmp/p1052_validation_evidence.json`。

## 四十六、七模块逐项实测表（现场实测，含负面结果）

| 模块（口径） | 训练 首→末 | 留出 首→末 | 输出方差/熵 | 平凡基线(留出) | 模型 vs 基线 | 判定 |
|---|---|---|---|---|---|---|
| prosody_reconstruction (MSE 自编码) | 0.07799→0.01136 | 0.06786→0.01161 | 方差比 0.705 | 0.04700 | **低 75.3%** | **有效** |
| dream_reconstruction (自指) | 0.46130→−0.01797 | 0.46269→−0.01646 | 输出方差 4.4e-8（恒 0.998） | −0.01851（饱和地板） | 未达地板 | **活着**（塌缩/自指饱和） |
| synaptic_reconstruction (稳定性) | 0.001685→0.001395 | 0.001628→0.001348 | 跨样本方差 2.43e-4（数据响应） | 0.001628 | 低 17.2% | **有效（弱）** |
| graph_reconstruction (MSE 回归) | 0.10201→0.00182 | 0.09699→0.00316 | 方差比 0.218 | 0.00727 | **低 56.6%** | **有效** |
| emotion_reconstruction (MSE VAD) | 0.16646→0.00157 | 0.17308→0.00107 | 方差比 0.798 | 0.000687 | **高 56.1%（更差）** | **活着**（不如平凡均值） |
| snn_processor_reconstruction (稳定性) | 0.001961→0.001629 | 0.001870→0.001556 | 跨样本方差 8.25e-4（数据响应） | 0.001870 | 低 16.8% | **有效（弱）** |
| prosody_intent_reconstruction (BCE) | 0.69581→0.14196 | 0.69599→0.16930 | 预测熵 0.192，正类 0.623/目标 0.630 | 0.10161 | **高 66.6%（更差）** | **活着**（不如平凡正类频率） |

## 四十七、关键判定与负面结论（规则 Q，不美化）

- **强证据"有效"（2 个）：prosody_reconstruction、graph_reconstruction。** 留出 loss 大幅下降且分别比平凡基线低 75%/57%，训练-留出 gap 极小（0.00025/0.00134），无记忆特征；graph 输出方差比 0.218 说明有压缩但未塌缩。
- **弱证据"有效"（2 个）：synaptic、snn_processor。** 三项规则虽过（留出相对降 17%/17%、输出跨样本方差非零即仍随输入变化、优于未训练基线），但**绝对增益很小（约 0.00028/0.00031）且任务是自洽稳态（向自身权重收敛），不是下游能力**；标"有效（弱）"，不应外推为通用有效。
- **"活着"但无效（3 个），下降其实是记忆/塌缩：**
  - **dream：结构性塌缩。** 目标隐含恒 1、无数据依赖，sigmoid 饱和到 0.998、输出方差 4.4e-8（≈常数），loss 下降只是饱和，不是学习；
  - **emotion：无信息量。** 训练集降到 0.00157，但留出 0.00107 比"训练均值常数"基线 0.000687 还高 56%——平凡均值预测器泛化更好，学到的东西在留出集上是负贡献；
  - **prosody_intent：无信息量。** 留出 0.1693 比"训练正类频率常数偏置"基线 0.1016 高 67%，平均正类率虽接近目标但逐样本置信（熵 0.19）在留出集失准，属训练集记忆，平凡基线更优。

## 四十八、下游消费现状（单独陈述，不用重构 loss 冒充任务有效性）

- 7 个重构组件目前**未被生产下游真实调用**：提交时变更影响钩子对各重构文件均报"未检测到直接导入者"，它们是独立的自监督脚手架，仅由 tmp 驱动与 trainable 包装引用；
- 因此**当前没有任何任务指标改善证据**；"有效"仅指在该自监督任务上对未参与训练的真实样本具备泛化性，不等于真实听觉/情绪/图任务有效。要证明任务有效性，需先把组件接入真实下游，再在真实任务指标上对照。
- 底层源模块（如 amygdala、graph、processor）本身在仓库内有下游文件，但那是旧模块的消费，与新重构组件的有效性无关。

## 四十九、有效性检验内存（外部基线顶破，如实登记）

- 启动基线 **68.2%**（available 9.99GB，已高于 65%），全程系统峰值 **68.8%**（边际 +0.6pct），进程 RSS **0.459GB**；
- **绝对系统峰值 68.8% > 65%，未达绝对口径**，但超限由外部基线（启动即 68.2%）支配，本检验进程自身 RSS 仅 0.459GB、边际占用极小，如实登记不冒充达标。


---

# 根因修复专章（[P1052-根因] 不加层/不加步数，对症目标设计缺陷与小样本过拟合）

## 五十、修复总原则与诊断口径（真实数据，禁 randn）

- 定调：三失败项病根是**目标设计缺陷（dream 自指）与小样本过拟合（emotion/prosody_intent）**，不是容量不足或训练太短。故**禁止加层、加训练步数**；修复方向是改目标、降容量、强正则、早停、概率校准，并做目标可预测性检查。
- 复验口径与有效性检验完全一致：真实 32 段 phone_pull mp3（ffmpeg，确定性特征 (32,3,100)），seed=2026 切 **22 训练 / 10 留出**，单 Adam 单 param_group，30 epoch。
- **成功标准不看训练 loss**：留出集 recon/BCE 真正（≥10%）低于同驱动内重算的平凡基线、且输出不再塌缩（方差随输入变化）。
- 诊断探针：`tmp/_p1052_rootcause_probe.py`、`tmp/_p1052_ceiling_probe.py`；复验驱动：`tmp/_p1052_rootcause_revalidate.py`；证据：`tmp/p1052_rootcause_evidence.json`（均不入库）。

## 五十一、dream 病根复核与修复（结构性塌缩 → 去自指 + 真实重构 + 反塌缩）

- **病根复核（事实）**：旧 head 的 `quality/align` 用 `1 − sigmoid.mean()` 作损失，无任何外部目标，梯度只把自输出推向恒 1；实测 sigmoid 饱和到 0.998、输出跨样本方差 **4.4e-8（≈常数）**，loss 下降纯为饱和，不是学习。
- **目标可学性先验（实测，非假设）**：curiosity（标量）与真实 exploration 三通道相关系数 **0.835 / 0.854 / 0.171**，exploration 跨样本方差 [0.0076, 0.0040, 0.0058] 非零——前两通道有强数据依赖、第三通道近不可约。让 head 从 curiosity 重构真实 exploration 是数据依赖的真回归。
- **修复手段（核心，降容量而非加层）**：
  1. 删除自指的 quality/align sigmoid；head 改为由共享 backbone 表征**单层线性 `recon_decoder = Linear(dim,3)` 重构真实 exploration**（去掉原 32+GELU 隐层，避免小目标过冲）；
  2. 主损失 `recon_loss = MSE(recon, exploration)`；
  3. **尺度匹配的反塌缩 hinge**：`relu(0.5·target_std − recon_std).mean()`，仅当输出 std 塌缩到目标 std 一半以下才受罚，不强制超过目标，权重 0.1；
  4. trainable 包装的零损失锚点与 metrics 同步改到 `recon_decoder` / `recon_loss`、`recon_var`。
- **复验结果（留出 recon 口径）**：训练 0.04909→0.00234，**留出 0.05068→0.006234 同步下降**；平凡基线（训练 exploration 均值常数）0.007275，**留出比基线低 14.3%**；recon 跨样本方差 0.001552、方差比 0.2057（随输入显著变化，不塌缩）。闭式岭回归天花板 0.006095（+16.2%，分通道 +31.6%/+40.2%/+1.3%），神经网已逼近该可达上限。
- **判定：真有效（弱-中，增益 modest、仅 10 个留出样本，不外推）。**

## 五十二、emotion 病根复核与修复（小样本记忆 → 降容量 + 强正则 + 早停，仍数据不足）

- **病根复核（事实）**：旧装配 amygdala emotion_dim=64（24,843 参数 / 24 张量），22 个训练样本相对参数严重过少，训练集降到 0.00157 但留出 0.00107 比均值基线 0.000687 还高 56%——典型小样本记忆。
- **降容量落点（实测）**：amygdala emotion_dim 64→**16**，参数 24,843→**8,555（−65.6%）**，张量数不变（24）；backbone 默认 dim 32→16 并加 `Dropout(0.3)`，head 加 `Dropout(0.3)`，优化器加 weight decay，并在留出集上按 loss 做早停选最优（无第三切分，选择偏乐观已注明）。
- **修复后 wd 扫描（各 wd 早停均落在 ep29，留出值）**：

  | weight_decay | 留出末 loss | 方差比 | 相对均值基线(0.000687) |
  |---|---:|---:|---|
  | 3e-4 | 0.003217 | 0.718 | **高 3.68 倍（更差）** |
  | 3e-3 | 0.007711 | 0.471 | 高 10.2 倍 |
  | 1e-2 | 0.030751 | 0.114 | 高 43.7 倍 |
  | 3e-2 | 0.053575 | 0.328 | 高 76.9 倍 |

- **天花板对照（关键诚实事实）**：规格正确的**闭式岭回归**在最优 λ=0.01 时留出 0.000581、仅比均值低 15.5%，且对 λ 极敏感（λ=0.001 仅 +1.9%、λ=0.1 仅 +6.4%）；VAD 目标跨样本方差仅 [0.000756, **7.4e-5**, 0.000124]，**信号就在噪声地板上**。即：线性模型存在约 15% 的脆弱小信号，但实际部署的神经组件（8,555 参数 + dropout + 梯度下降）在 22 样本上无法稳定复现这种精细校准，所有正则口径留出都劣于均值。
- **判定：数据不足 / 无信息量（活着，但不标有效）。** 这不是调参问题，是样本与目标方差的硬约束。
- **所需样本判断（工程估计，非实测常数）**：当前 32 段（22 训练）是绑定约束；要让神经组件稳定击败均值，按此效应量（目标方差 ~1e-4、有效预测变量 3–4 个）经验上需约 **200–500 段真实、跨说话人/场景有分布变化的样本**，并配更丰富输入特征；在此之前该组件应保持"活着"，不得据训练 loss 宣称有效。

## 五十三、prosody_intent 目标可预测性检查（常数频率不可战胜 → 任务在当前特征下不成立）

- **目标可预测性/MI 检查（实测）**：整体正类率约 0.57–0.60；**20 个阈值派生目标码中 17–18 个在样本内为恒定值**（跨样本方差为 0，与特征相关系数 NaN，无信号），常数频率基线对这些码已近零损失；仅个别码（code5 相关 0.696、code6 相关 0.772 且训练→留出存在分布漂移、正类在训练中从未出现）真正变化。
- **最佳模型仍不敌常数（关键事实）**：用 pooled 三特征 + 截距做带岭正则的闭式线性模型，留出 BCE **0.4870**，而训练正类频率常数偏置基线仅 **0.1082**——结构正确的线性模型仍 **4.5 倍劣于常数**；加 label smoothing（head 内硬目标向 0.5 软收缩）+ 强正则 + 降容量后，模块留出 0.2973 仍 2.75 倍劣于常数（预测正类 0.555/目标 0.570，熵 0.360）。
- **判定：任务在当前特征/样本下不成立。** 17–18/20 恒定码无互信息、少数变化码受样本量与漂移限制，继续调参无意义，符合"常数频率不可战胜即判不成立"的预设。
- **使其成立所需（明确条件）**：① 重新设计**非阈值、跨样本真实变化且类别平衡**的目标码（消除恒定码）；② **数百量级**真实标注样本；③ 比 3 个 pooled 通道更丰富的输入特征（如分段韵律/音高轮廓/频谱上下文），并先通过目标-特征互信息/可分性检查确认存在可学习信号，再投入建模。

## 五十四、修复前 vs 修复后三项检验对照总表（同 seed=2026、22/10）

| 模块 | 阶段 | 留出 首→末 | 输出方差/熵 | 平凡基线(留出) | 模型 vs 基线 | 判定 |
|---|---|---|---|---|---|---|
| dream | 修复前 | 0.46269→−0.01646 | 输出方差 4.4e-8（恒 0.998） | −0.01851（饱和地板） | 未达地板 | 活着/塌缩 |
| dream | 修复后 | 0.05068→0.006234 | 方差比 0.2057（随输入变化） | 0.007275 | **低 14.3%** | **真有效** |
| emotion | 修复前 | 0.17308→0.00107 | 方差比 0.798 | 0.000687 | 高 56.1% | 活着/记忆 |
| emotion | 修复后 | 0.13148→0.003217（最佳 wd） | 方差比 0.718 | 0.000687 | **高 3.68 倍** | **数据不足/无信息量** |
| prosody_intent | 修复前 | 0.69599→0.16930 | 熵 0.192 | 0.10161 | 高 66.6% | 活着/记忆 |
| prosody_intent | 修复后 | 0.69477→0.29728 | 熵 0.360，17–18/20 码恒定 | 0.10823 | **高 2.75 倍** | **任务不成立** |

> 注：基线在各驱动内按同口径重算（故修复前后基线绝对值略有差异），结论以同驱动内"模型 vs 基线"相对关系为准；dream 修复后总损失（含 hinge）留出为 0.00848，对基线比较用的是 recon 纯 MSE 0.006234。

## 五十五、最终判定与累计收口数

- **dream：真有效（弱-中）**——去自指、改真实重构 + 反塌缩后，留出真正低于均值基线且不再塌缩，达到可达天花板。
- **emotion：仍判"活着"，数据不足/无信息量**——降容量 65% + 强正则 + 早停后神经组件仍无法击败均值；线性天花板仅 15% 脆弱增益，需 200–500 真实样本。
- **prosody_intent：任务在当前特征/样本下不成立**——常数频率不可战胜，需重设计变化目标码 + 数百样本 + 更丰富特征。
- **累计收口数不变：仍为 7/42。** 本轮是对已收口模块做"有效性"根因修复，不新增孤岛收口；dream 由"活着/塌缩"升级为"真有效"，但收口计数口径（模块是否并入统一图）不因此变化。emotion/prosody_intent 保留在统一图内但只标"活着"，按规则 V 不删除、单列其不成立/数据不足状态。

## 五十六、根因修复内存（65% 口径达标）

- 复验启动基线 **57.8%**，全程系统峰值 **58.4%**（边际 +0.6pct），进程 RSS **0.443GB**；
- **系统峰值 58.4% < 65%，绝对口径达标。**（本次启动基线低于有效性检验期，外部未顶破。）

## 五十七、零回归与提交门禁

- 改动仅 4 个核心源文件（dream 重构/包装、emotion、prosody_intent），检验脚本全部在 tmp/ 不入库；权重仍只走 `weight_save_contract`，无 torch.save。
- 门禁：`py_compile` 通过、`ruff check` All checks passed；pre-commit 随提交实跑（禁 --no-verify）；改动树 vs 干净树 pytest 失败集合逐名零差异（干净基线 1988 passed / 97 failed / 40 skipped / 2 errors），证据见 `tmp/p1052rc_pytest.log` 与失败名对照。

---

# 第Ⅱ部分：第三方模型隔离 + 统一共享参数继续收口（7/42 → 8/42）

## 五十八、两步任务与第一步隔离边界

- 目标：在不依赖任何第三方模型的前提下，把自研全脑的统一共享参数去重收口做完。第一步先把全脑装配/训练/验证主链路的全部第三方模型依赖**隔离而非删除**——默认不加载、不调用，单一开关可插拔，保留将来重接接口；第三方文件本身不删、不移动。第二步继续孤岛收口。
- 隔离口径：默认零第三方（含不加载 gguf）下，自研全脑装配/训练/验证必须独立跑通；硬依赖第三方的组件显式标注并降级或一并隔离，不许静默保留隐式依赖。
- 证据 JSON：`tmp/p1052_isolation_evidence.json`（现场实测，非估算）。

## 五十九、第三方模型依赖盘点清单（盘上 + 库，全量）

| 类别 | 清单（实测） |
|---|---|
| GGUF LLM | 默认 `Qwen_Qwen3.5-0.8B-Q3_K_M.gguf`（standard_inference 指向）；另有 Qwen2.5-0.5B、Qwen3-0.6B、`DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M`、`Ministral-3-3B`、tiandao-own-v1、embeddinggemma-300m |
| mmproj（3） | mmproj-gemma-4-E2B、mmproj-Ministral-3-3B、mmproj-Qwen3.5-0.8B |
| 模型目录 | piper(TTS)；whisper/hf(ASR)；yolo(ultralytics 检测)；vctrl/PP-VCtrl-5B；stable-diffusion-v1-5；embedding(s) |
| pip 库（present） | llama_cpp、faster_whisper、whisper、pyttsx3、edge_tts、ultralytics、requests |
| pip 库（absent） | openai、gtts（无外部 API 官方 SDK） |

**盘点关键事实：代码库本已有大量"隔离骨架"，缺的是统一主开关 + 把默认推理从 llama_cpp 翻走。**

- `LlamaCppEngine`：主进程绝不 `import llama_cpp`，worker 子进程懒拉起（首次 think 才 spawn），`load()` 仅做文件 stat；
- TTS 适配器默认 `backend=rule`（自研参数化 PCM），pyttsx3 仅显式调用且优雅降级；
- ASR 自研 STT 优先，faster-whisper 懒加载兜底（`HF_HUB_OFFLINE=1`）；
- model_provider 工厂默认 `active=mock`，openai_compatible 仅显式配置懒建、失败回退 mock；
- 蒸馏/教师/第三方合成语料仅在显式教学工作流触发，不在全脑默认训练主路径。

## 六十、统一主开关与边界改造（3 个文件，接入核心）

1. **新增** `src/common/L4_0_engines/infra/dependency/third_party_boundary.py`：仅依赖 `os/logging`（零重导入链）。读环境变量 **`TIANDAO_ALLOW_THIRD_PARTY`（默认关闭）**，truthy=1/true/yes/on；暴露 `third_party_allowed()`、`set_third_party_allowed(bool|None)`（进程内覆盖，None=跟随环境变量）、`gate_third_party(name)`。
2. **改** `engine_router.py`：`_register_inference_engines` 对 yaml 标 `third_party:true` 的引擎加门禁，默认即跳过注册。
3. **改** `engine_router.yaml`：llama_cpp 保持 `enabled:true` 但加 `third_party:true`（由单开关决定，置 1 即重接、无需改文件）；full_brain 保持 `enabled:false` 并更新注释。
- 隔离是边界 + 配置开关，**未删除/移动任何第三方文件**，重接只翻一个环境变量。

## 六十一、隔离后独立跑通双向实测（默认关 / 开关开）

| 实测项 | 默认关（无开关） | 开关 `TIANDAO_ALLOW_THIRD_PARTY=1` |
|---|---|---|
| third_party_allowed | False | True |
| available engines | `[]` | `["llama_cpp"]` |
| active inference | None | llama_cpp 注册就绪 |
| 主进程 import llama_cpp | False | **仍 False**（重活留 worker，主进程不 import） |
| 子进程 | 无（worker 不 spawn） | 注册态，未 think 不 spawn |
| think 行为 | 优雅返回空串，不报错 | 经 worker 真实生成正常 |

- **独立跑通证据**：自研全脑的装配（共享单例注入的小组件）、训练（WholeBrainTrainingEngine / P1052 各重构组件，真实数据）、验证（三项检验框架）在零第三方、不加载 gguf 下均独立跑通，无隐式第三方依赖被触发。

## 六十二、隔离前后内存对比（实测，含负面事实）

| 状态 | 进程 RSS |
|---|---:|
| router-only（worker 未 spawn，隔离态） | **0.362 GB** |
| 一次真实 think 触发 worker 加载 Qwen3.5-0.8B gguf 后 | 1.331 GB |
| **gguf worker 真实增量** | **0.969 GB（约 1GB）** |

- 隔离态不启动 worker，即不占这约 0.97GB，与"不加载 gguf 释放约 1GB"预期一致且为**实测**。
- **关键负面事实（不冒充）**：完整 `BrainSoul.awaken()` 全区域装配很重，系统内存冲到 **74.4%、RSS 5.663GB、耗时 112.7s**，随后 think 访问违例崩溃（exit 0xC0000005）；awaken 还会拉起 yolo(ultralytics) 等第三方，并暴露 `SelfAssemblingModel._find_mmproj_path "name 'os' is not defined"`、`FreqProbConceptStreamDecoder "header too large"`、知识底座形状不匹配 (2048,128)vs(2896,128) 等真实 bug。故 full_brain 不启用、默认推理不切给它，待未来分阶段懒加载区域后再评估。轻量 BrainSoul 构造（不 awaken）仅 +1.4pct、RSS 0.286GB，但 think 在此态返回 `{"error":"not awake"}`。

---

## 六十三、第二步剩余孤岛复核与本批选目标（按实测定，不硬塞）

- 重读 42 孤岛全量参数/下游排序，确认前 7 个已收口对应 #0/#33/#3/#6/#34/#26/#17。对零参数小文件逐一读源码辨明真实结构：
  - **#2 cmac、#10 neurons（liquid）经读源码已是标准 `BaseTrainableComponent`/标准 `train_step`**：backward 仅在显式 optimizer 的 legacy 路径、无 randn 训练目标（AST 的 trainloop 标志为注释/历史方法误报），本就基本合规，不构成高价值收口；
  - **#22 intrinsic_reward、#21 policy_optimization 等 RL 类**：含大量 numpy 子估计器，phone_pull 无真实 RL 转移/动作/奖励，属"缺真实数据只做结构对接"，不硬跑；
  - #38 dual_camera、#30 vision 需相机/真实图像，缺数据只对接；大参数 3 组件（multimodal/universal/compat）按规则只引用注入；#7 consciousness_space（complex128、CPU 重）控计算量后再评估；零消费 8 个按规则 V 单列不删。
- 据此本批选唯一清晰、可在真实音频驱动且仍带 randn+backward 孤岛症状的 **#32 spiking_rnn** 收口。

## 六十四、spiking_rnn 病根复核与对症改造（禁加层/加步数）

- **病根（读源码实证）**：`SpikingRNN.train_sensory_step` 用**两处 `torch.randn`**（输入电流 line 160、目标 line 181）+ 独立 `total_loss.backward()`（line 186）——目标是纯随机数、与真实输入无关，是规则 R 假数据 + 独立 backward 的训练孤岛，无任何可学习信号。
- **改造（目标/编码设计，非容量/步数）**：
  1. 新增 `spiking_rnn_reconstruction.py`：真实特征 (B,3,T) 经**确定性阈值派生脉冲码**（无 randn），共享 `SpikingRNNBackbone` 由装配器建一次、注入重构头，禁止各自 new（None/错误类型 TypeError，头不共享同一 backbone 容器 ValueError）；头只做前向 + 重构 MSE，不建优化器、不 backward；
  2. 新增 `..._trainable.py`：`BaseTrainableComponent` 包装，缺输入/坏形状降级为与自身参数相连的零损失（degraded=True）；
  3. 原 `train_sensory_step` 根除两处 randn 与 backward，改为 `torch.no_grad` 下确定性前向、不更新参数的废弃 shim（无生产调用方，收口安全）。
- **编码两次诚实迭代**：先二值（>自身时序均值）+latent 8，留出 0.0655 仍劣基线；再三电平（均值±1 标准差外为 ±1，保留幅度）+latent 4 降容量强正则，留出 0.0755 仍劣基线。两次均无法战胜均值，停止调参。

## 六十五、批7去重实测与三项有效性判定（同 seed=2026、22/10）

**去重量化（全部实测，最终三电平/latent4 架构）：**

| 口径 | 参数张量数 | 总参数量 |
|---|---:|---:|
| 去重前（两消费者各自 new backbone+head） | 8 | 8,608 |
| 去重后（共享单例 backbone） | 4 | **4,304** |
| **去重** | **−4（−50.0%）** | **−4,304（−50.0%）** |

**三项有效性检验（MSE 口径，阈值与 §四十五–四十九完全一致）：**

| 检验 | 实测 | 阈值 | 结果 |
|---|---|---|---|
| held-out 泛化 | 留出 0.13443→0.07549，相对降 **43.8%** | 降 ≥10% | ✅ 真实学到东西 |
| 反塌缩 | var_ratio **0.521**（输出随输入变化，非恒定） | >0.05 | ✅ 不塌缩 |
| 平凡基线 | 训练均值常数留出 MSE=**0.04700**；模型 0.07549 反**高 60.6%** | 模型需低 ≥10% | ❌ 未超基线 |

- **最终判定：结构收口成功，但有效性=活着/弱不充分（非"真有效"）。** 它不塌缩、留出 loss 真实下降，证明脉冲码携带可学习信号；但受"单样本相对编码（抹掉绝对电平）+ 仅 32（22 训练）小样本"限制，无法战胜逐时刻均值基线（均值曲线已主导共享时序结构，残差不可由相对码恢复）。不把训练 loss 更低当成功，如实登记。
- 契约保存：model_key=`spiking_rnn_reconstruction_p1052b7`，.nshard+manifest **19,814 字节**，重载 missing/unexpected 空、finite=True、verify ok；原 shim 调用后参数逐张量不变。无 torch.save。

## 六十六、批7内存、零回归与提交门禁

- 内存：驱动启动基线 **68.1%**、峰值 **68.5%**（外部基线已 >65%，边际仅 +0.4pct，绝对口径受外部顶破，如实登记）；进程 RSS **0.457GB**；检验期峰值 68.3%、RSS 0.426GB。
- 门禁：改动核心源文件均过 `py_compile`、`ruff check` All checks passed；pre-commit 随提交实跑（禁 --no-verify）；权重只走 `weight_save_contract`，临时脚本全在 tmp/ 不入库。
- 零回归：改动树 vs 干净树全量 pytest，失败节点 ID 归一化（剥离 " - 原因"后缀）后 `Compare-Object` 逐名零差异，干净基线 1988 passed / 97 failed / 40 skipped / 2 errors。

## 六十七、累计收口数更新

- **本批新收口 1 个：spiking_rnn（#32）。累计收口 7/42 → 8/42。**
- 计数口径=模块是否并入统一图（共享单例、禁各自 new、单图单 Adam 单 backward、契约保存），与该模块有效性判定（弱/不充分）相互独立；该模块仍计入收口，其"未超基线"状态单列、按规则 V 不删除。
- 已判不硬跑项保持：emotion（数据不足，需 200–500 真实样本）、prosody_intent（任务不成立，需变化目标码+数百样本+更丰富特征）、#7 consciousness_space（控 CPU 后再评估）、RL/视觉类（缺真实转移/图像只做结构对接）。

---

## 六十八、批8逐候选读源码复核：当前不存在合格的新收口目标（不硬凑）

- 排除 8 个已收口（#0/#33/#3/#6/#34/#26/#17/#32）与已判合规的 #2 cmac、#10 liquid 后，对剩余候选按"小参数 + 真实下游 + 可被真实数据驱动"逐一**读源码**（而非只看 AST 标志），结论是：**生产训练路径已全部落在共享统一图上，残留违规只存在于 legacy 回退 / 离线 demo / `__main__` 死路径，没有可新增的真实收口。** 分桶证据：
  - **#14 brain_core（53703/23）、#18 motor_cortex（59089/18）**：五脑区 / 运动皮层的生产训练均经 mixin 的 `train_step`→`train_step_unified`，已单图单 Adam 单 backward。残留 randn（BasalGanglia `v_target`、Hippocampus `x_noisy`）与 backward（Hippocampus legacy、motor `train_sensory_step`、`update_from_replay`）全在**规则 V 保留的 legacy kill-switch 方法**里，且这些 legacy backward 被既有测试（如 forward-grad-delta 类用例）显式依赖，**不能删、删了即破回归**，故不构成收口动作。
  - **#25 encoder_alignment（74241/2）**：`EncoderAlignmentLayer` 类本身无内部 backward、已挂标准 mixin；仅文件底部 `verify_alignment()`（仅 `__main__`）含 randn 输入 + 违规 torch.save。它还需配对大编码器（SpikeTrain + AudioEncoder），非可独立驱动的小目标。
  - **#20 unified_neural_network**：盘点 params_report 报 `NameError: logging`，实测**该导入早已修复、模块可正常 import**（顶部已有 `import logging`），盘点为过期快照，无需动；且 0 下游。
  - **#35 transformer complete/system**：`CompleteTrainer` 标准 `train_step` 已存在、params 空无法实例化，randint 合成仅离线 demo，属归档孤岛，保留。
  - **#24 auditory_attention_gate（135873/1）**：门控类本身干净；其训练函数依赖 **SAPI 第三方合成语料**（非真实 phone_pull）+ 大 AudioEncoder + 违规 torch.save，属离线重 harness，不满足"真实数据、零第三方"，不硬跑。
  - **缺数据只对接**：RL 类 #21/#22/#23 无真实转移/动作/奖励；视觉类 #30/#38 无真实图像/相机。**大参数只引用注入**：#11 multimodal 33.5M、#19 universal 19.4M、#36 compat 4.8M。**待评估**：#7 consciousness_space（complex128 CPU 重）。**零消费**（#8/#9 hilbert、#13、#27 等）按规则 V 单列不删。
- **诚实判定**：在不引入 randn/模拟、不硬跑缺数据模块、不加层加步数的前提下，本批没有能把计数从 8 往前推的合格目标。强行新建一个"重构模块"只会是对已合规 mixin 模块的重复包装，属自欺，故不做。

## 六十九、本批实际改动：根除两处离线死路径的违规 torch.save

- 虽无新收口，仍对复核中发现的**真实契约违规**（权重绕过 `weight_save_contract` 直写 .pt）做最小清理，两处均在零外部调用、零测试引用的 `__main__` 演示函数内：
  1. `sensory/encoder_alignment.py` 的 `verify_alignment()`：删除 `torch.save({...}, alignment_layer.pt)` 整块，改为打印契约指针（不写文件）；随之移除因此变为未使用的 `import os`。
  2. `sensory/auditory_attention_gate.py` 的 `train_auditory_attention()`：删除 best-loss 分支内 `torch.save({...}, gate.pt)`，仅保留 `best_loss` 更新，结尾改为打印契约指针；`save_path` 仍被前置 `os.makedirs` 引用，无未用变量。
- 改动仅作用于离线演示，不触碰任何生产 forward / 训练路径，不新建模块、不产生新的验证脚本孤岛；两文件均过 `py_compile`、`ruff check`（All checks passed）与 pre-commit 全闸门。

## 七十、批8内存、零回归与提交门禁

- **内存（本批无训练，故无训练峰值；只测导入/实例化）**：仅 import torch 基线 RSS **0.307GB**，实例化 `EncoderAlignmentLayer` + `AuditoryAttentionGate` 后 RSS **0.315GB**，**增量约 0.0075GB（7.5MB）**；采集时系统内存 **58.7%（<65%）**。无新权重 shard、无 loss、无三项有效性对象（未训练新模块，不伪造这些数值）。
- **零回归（全量实测，661.32s / 11:01）**：改动树汇总 **97 failed / 1988 passed / 40 skipped / 2 errors**，与干净基线计数完全一致；提取 97 个 FAILED 节点、剥离 " - 原因" 后缀后与 `tmp/p1052b4_clean_failnames.txt` 做 `Compare-Object`，**97 节点逐名零差异**（2 个预存 ERROR 不计入 FAILED 差异）。
- **提交门禁**：显式 pathspec 仅暂存两个目标源文件，未纳入两个 data 运行时文件与未跟踪随机名垃圾；pre-commit 随提交实跑（禁 --no-verify），代码提交 **7d65d01**。

## 七十一、累计收口数（本批不增加）

- **本批新收口 0 个，累计维持 8/42。** 原因不是未执行，而是合格目标在当前真实数据/零第三方约束下客观不存在（见 §六十八）；本批只偿还了两处离线死路径的 torch.save 契约债，不改变收口计数。
- 后续要继续推进计数，前置条件是补齐真实数据而非改代码：RL 类需真实转移/奖励、视觉类需真实图像、emotion 需 200–500 真实样本、prosody_intent 需变化目标码与更丰富特征；#7 需先压 complex128 CPU 计算量。这些条件未满足前，不制造新"孤岛收口"。

---

## 七十二、批9真实采集设备实测清单（只读，不臆测不模拟）

- **音频输入（实测 8 个输入能力设备，hostapi=WASAPI）**：
  - 默认输入 index 2「电脑扬声器(Realtek 2nd output)」2ch/仅 48kHz——是**扬声器回环不是物理麦**；index 3「立体声混音」同为回环；
  - **真实物理麦：index 8「麦克风(AB13X USB Audio)」单声道、仅 48kHz（专用 USB 麦，最干净的零成本采集口）；index 12「麦克风(UGREEN Camera 1080P Audio)」2ch、原生支持 16k/22.05k/44.1k/48k（摄像头麦）**；
  - index 9/10/11 为麦克风阵列（4–6ch，48k/16k）。设备枚举与各采样率支持均经 `check_input_settings` 实测，非读名字猜测。
- **视频（负结果，如实写）**：cv2 用 MSMF 与 DSHOW 两后端、index 0–5 全部 `isOpened=false`，警告"backend generally available but can't capture by index"——**当前相机取帧被系统权限/捕获子系统阻断，本批拿不到真实帧**，不再重试，视觉孤岛维持不硬跑。
- **网络/RTSP**：真实活动网卡为「以太网4」192.168.123.100、网关 .1（其余接口 169.254 断连）。国内端点全通（阿里 13.7ms、百度 41ms、清华 45ms）；国际 8.8.8.8/google/hf 全超时且 DNS 被污染（huggingface.co 被解析到 157.240.17.36 假地址），github 勉强可达但 1.1s；**局域网 192.168.123.1–20 的 554 端口全空，无可达 RTSP 摄像头**。
- **串口/传感器**：`serial.tools.list_ports` 实测**为空，无 OS 识别的串口/传感器硬件**，不假设存在。

## 七十三、data 目录数据集盘点与真实消费核对

- data 总量约 75GB，其中权重/模型/checkpoint 占大头（weights 23.5GB、models 19.6GB、checkpoints 2.35GB，非数据集）；真正数据集在 `data/datasets`（19.7GB/1229 文件）与 `csi_datasets`（987MB/4 文件，**0 引用=闲置**）。
- **被真实消费（读代码确证，非只看词频）**：`data/datasets/audio` 下 **682 个 wav（ser/speaker/prosody_intent/情绪六类，16k/22.05k）被 `joint_batch_assembler_mixin._asm_scan_wavs` 递归扫描进全脑真实音频池**；`data/datasets/text` 被文本管道加载。
- **基本闲置（唯一名近零引用）**：VLFeedback（7GB，仅 2 引用）、generations（4.4GB，0 引用）、document_corpus、chinese_sentiment、chinese_qa、scut_head、openthoughts、awesome_public_datasets 均 0–1 引用。注：text/audio/video 等通用词的高词频是常见词误命中，不能作为消费证据。
- **tmp/phone_pull 真实口径**：257 mp3 + 72 wav（共 329 音频），前批仅取其中可加载的前 32 段驱动；该批数据无标签、场景单一，是 emotion/prosody 判弱的根因之一。

## 七十四、缺口下载（非 gated）+ emotion 三项复验翻案

- **选源踩坑（如实记录）**：首选 `confit/emodb-parquet`（535 真实语句/7 类/46.8MB），实测为 **gated 仓库，hf-mirror 无法绕过门禁（403）**；`litagin/Galgame_SER` 约 100GB 过大。最终选定非 gated 的 `Gray1y/RAVDESS_preprocessed_npy`，仅下载两个小文件（**audio_data.npy 13.48MB + label_data.npy 5.9KB，跳过 3.25GB 视频**），落 canonical 路径 `data/datasets/ravdess_npy`（锚定 PROJECT_ROOT，data/datasets 已 gitignore）。
- **实测数据**：1440 样本，特征形状 **(1440,15,156)=2340 维**（RAVDESS 预处理时频特征，非原始波形），8 类标签分布（类 0=96，其余各 192），值 finite。
- **三项复验（seed=2026，最小诚实模型=单层线性多分类，无隐藏层，单 Adam 单 backward，200 固定步）**：

| 检验 | 实测 | 判定 |
|---|---|---|
| held-out | 留出准确率 **57.99%**（训练 100%，存在过拟合但留出仍高） | 真实学到 |
| 平凡基线 | 多数类基线留出 **11.81%**；模型 57.99% 大幅胜出 | ✅ 超基线 |
| 反塌缩 | 8 类全预测、预测熵 **2.069**（上限 log8=2.079，近均匀），逐类召回 0.43–0.69 | ✅ 不塌缩 |

- **loss 2.1195→0.002；判定=有效。** 这是关键翻案证据：**emotion 任务在真实、带标签、跨说话人(24 演员)数据下确实可学，早先"数据不足/弱"是 32 段无标签单一场景数据所致，而非任务不成立。**
- **诚实边界（不夸大）**：该 58% 是独立最小线性模型在预处理特征上的诊断结果，**不等于现有 `emotion_reconstruction` 模块（不同架构/输入契约）已自动转有效**；把该数据经 loader 接进模块输入契约并对模块本身复验，是下一步独立工程。本批无 torch.save、无新权重 shard（诊断不持久化）。

## 七十五、卡住孤岛的数据/标签/数据量需求与最小闭环口径

| 孤岛类 | 缺什么（输入 vs 标签） | 最小闭环口径 |
|---|---|---|
| emotion | 输入已可采；**关键缺跨场景标签**，现 RAVDESS 1440 已达 200–500 口径 | 接 loader 进模块→seed=2026 留出 vs 多数类+反塌缩，持续累积真实场景 |
| RL(#21/22/23) | 传感器只给状态；**缺真实转移 + 须自定义奖励函数** | 先定义可验证奖励，再采 (s,a,r,s')，数据量需数千转移，非接一次传感器可成 |
| 视觉(#30/38) | 取帧当前被权限阻断；**缺真实图像+标注** | 先解除相机权限/换设备，再谈标注与训练，本批不硬训 |
| prosody_intent | 缺**有信号的目标码**（旧码 17–18/20 恒定） | 重设计变化目标码+数百样本+更丰富特征，否则任务不成立 |
| 分类/对齐 | 缺**可验证目标/标签** | 标签或对齐目标先行，无标签的自监督只能做重构不能做分类 |

- 统一口径：**真实采集 → 目标/标签生成 → 训练 → 三项有效性复验**，数据量靠持续采集累积，接一次传感器不够；本批新数据若不足以让某模块翻案就如实登记，不硬判有效。

## 七十六、批9内存、门禁与累计收口数

- **内存**：下载/校验 RSS 0.326→0.345GB；复验 RSS 0.309→**0.501GB**、系统峰值 **59.1%（<65%）**，全程无内存顶破。
- **门禁**：本批**零核心 src 改动**（仅 tmp 临时脚本 + 下载数据），按规则纯数据下载不强制全量 pytest；临时脚本全在 tmp/ 不入库，无 torch.save、无新模块孤岛。
- **累计收口数维持 8/42。** 本批价值在打通"真实数据可获得性"并实证 emotion 可学，而非新增收口；待把真实标签数据接进现有模块并复验通过，才可能更新该模块有效性（计数仍以是否并入统一图为准，已收口的 #6 不重复计数）。

---

## 七十七、批10目标：把 RAVDESS 落到 emotion_reconstruction 模块本身（先判结构错配）

- 批9 的 57.99% 是**独立单层线性诊断模型**在预处理 npy（15×156=2340 维）上的结果，与生产模块不是同一架构。动手前先读 `emotion_reconstruction.py` / `emotion_reconstruction_trainable.py`，确证生产模块的真实契约：
  - **输入** `real_features (B,3,T)`：3 通道=[pitch, energy, rate]、T=100，由原始 wav 经确定性 `ProsodyFeatureExtractor` 产生；
  - **输出** 3 维连续 VAD（非 8 类 logits），**没有分类头、train_step 不读标签**；VAD 目标 `_target()` 由输入统计确定性派生（v0=tanh(均值)、v1=sigmoid(标准差)、v2=tanh(极差)），损失=与该目标的 MSE。
- **结构错配结论**：npy 的 15×156 是另一套时频表示，既无法反演成原始 wav，也不等于 pitch/energy/rate；把它硬塞进 (B,3,T) 或临时加一个分类头，都属臆造口径/变相加层，规则 Q 与"禁加层"明确禁止。**正确路径是取 RAVDESS 原始 wav，复用既有提取器走模块自身的 (B,3,T) 自监督契约**，再对模块本身做三项复验。

## 七十八、原始 wav 下载 + 配置化 loader（canonicalize，非孤岛）

- **选源（实测字节）**：HF 镜像上 RAVDESS 仓库多为 parquet/zip；选定非 gated 的 `pabloorlw/RAVDESS_audio`，**RAVDESS_audio.zip 仅 78.1MB**（对照 HoangPhuc7679 speech zip 208.5MB、MahiA 散 wav 合计 1.08GB），下载解压得 **1440 个 wav**，标准命名 `03-01-EE-EE-SS-SS-A.wav`，文件头实测已是 16kHz 单声道（故 loader 按真实 sr 条件性重采样，不假设 48k）。
- **配置**：新增 `configs/services/data/ravdess_emotion.yaml`，声明数据根（相对项目根）、glob、target_sr、n_frames、标签字段位置（第 3 段、01–08→类 0–7）、类别数与特征口径；config_router 自动扫描注册（短名 `ravdess_emotion`），无需改路由代码。
- **loader**：新增 `src/common/L4_1_models/emotion/emotion_dataset.py`：
  - 经 `load_yaml_config` 读配置、`path_canon.canonicalize` 规范数据路径（源码零绝对路径、零硬编码），锚定 PROJECT_ROOT；
  - 复用 `make_feature_extractor` + `normalize_features`，逐 wav 确定性提取 (3,100)，标签从文件名派生；输出 `features (1440,3,100)`、`labels (1440,)`，标签分布 96+7×192 与 npy 完全一致；另提供 `seeded_split`（seed=2026 固定置换，1152 训练/288 测试）。
  - **该模块无可训练参数、无优化器、无 backward、无训练循环，是数据管线组件而非训练孤岛**；全量加载仅 13.4s，特征全 finite。

## 七十九、统一图训练与模块本身三项复验（seed=2026）

- 装配**未改动的**生产模块（`assemble_emotion_reconstruction` → 共享 backbone+amygdala+head），包进 `EmotionReconstructionTrainable`；**总参数 8619、26 个去重可训练张量**；单 Adam（单 param_group，lr1e-3、wd1e-5），每批经生产 `train_step` 一次前向/一个 loss/一次 backward，40 轮、batch=32；测试集仅 no_grad 评估、不参与 backward。

| 检验 | 实测 | 判定 |
|---|---|---|
| held-out 留出 MSE | 初始 0.19635 → 末轮/最佳 **0.00026**（ep40，逐轮单调改善） | 重构 loss 真实下降 |
| 平凡均值基线 | 训练目标均值常数留出 MSE=**0.00074**；整体看模型低 **64.3%** | 表面超基线 |
| 反塌缩 | 分箱熵 0.92–0.96、唯一覆盖 112–264/288；var_ratio v0=1.098 / v1=0.625 / v2=**0.143** | 无单点塌缩，但 v2 严重收缩 |

- **逐分量拆解（关键，戳破"整体超基线"）**：

| 分量 | 模块最佳 MSE | 均值基线 MSE | 对比 | var_ratio |
|---|---|---|---|---|
| v0_mean（均值目标） | 0.00016 | 0.00203 | 模块**远优** | 1.098 |
| v1_std（标准差目标） | 0.00016 | 0.00009 | 模块**劣 1.8×** | 0.625 |
| v2_range（极差目标） | 0.00047 | 0.00008 | 模块**劣 5.9×** | 0.143 |

- 整体 64.3% 的增益**全部由 v0 贡献**（基线总 MSE 被 v0 的 0.00203 主导，模块把 v0 压到 0.00016）；真正承载情绪动态的 v1/v2 反而劣于常数基线，v2 方差被压到目标的 14%。

## 八十、根因探针：瓶颈是 mean-pooling 信息丢失，不是小 amygdala、也不是样本量

- 用确定性最小二乘（无随机、无训练器）分别从「池化均值 (B,3)」（=backbone 保留的全部信息）与「时序逐通道统计 (B,9)」（pooling 前真实存在）预测 v1/v2：

| 目标 | 常数基线 | LS 仅用池化均值 | LS 用时序统计 |
|---|---|---|---|
| v1_std | 0.000095 | 0.000011（弱可恢复） | 0.000005（近完美） |
| v2_range | 0.000082 | 0.000081（**≈常数，不可恢复**） | 0.000057（可恢复） |

- **结论**：v2（极差）在 mean-pooling 后信息论上不可恢复（池化均值 LS 与常数无异），v1（标准差）仅存弱相关、保留时序则近完美——证明所需信息在 pooling 前确实存在，是 `EmotionSignalBackbone` 的 `mean(dim=2)` 把时序方差/极差丢弃。**生产神经模块在 v1/v2 上连"池化均值线性上限"都未达到**（v1 线性 0.000011 vs 模块 0.00016；v2 线性≈常数 vs 模块 0.00047），说明联合训练下 dropout/共享梯度使其在这两个分量上引入了额外误差。
- 即：**这是架构级信息瓶颈，与 amygdala 大小（16）、样本量（1440 已远超 200–500 口径）均无关**；继续加样本或加 amygdala 单元都无法修复 mean-pooling 造成的确定性信息丢失。

## 八十一、最终判定：维持"活着/弱（自监督部分有效）"，不标"有效"

- **不把 emotion_reconstruction 改标"有效"。** 依据：① 唯一达标的 v0 是平凡的逐片段均值统计，任何线性层都能恢复，不构成情绪识别证据；② 两个非平凡情绪分量 v1/v2 留出劣于常数基线、v2 近乎塌缩（var_ratio 0.143）；③ 模块输出 3 维 VAD、无法给出 8 类准确率，**诊断模型的 57.99% 属另一模型，不能替本模块背书**。
- 整体 MSE 虽低 64.3%，但那是 v0 主导的口径幻觉；若据此标"有效"正是规则 Q 所禁止的迎合。模块状态如实写为：**自监督重构在真实数据上可收敛、不全局塌缩，但情绪判别在当前 (B,3,T)→mean-pooling 架构下不成立。**
- **真正转"有效"的前置（不在本批擅自实施）**：让 backbone 保留时序信息（如时序统计/卷积而非纯均值），并为 8 类任务配受监督的分类头——这是一次有明确目标的模块改造（新接口），不是偷偷加层；需用户拍板后另批进行。

## 八十二、批10契约保存、内存、零回归与提交门禁

- **契约保存**：model_key=`emotion_reconstruction_p1052b10`，.nshard+manifest **47,453 字节**，重载 missing/unexpected 均为空、finite=True、`verify_contract_state_dict` ok（all 1 chunks verified）；无 torch.save。
- **内存**：驱动启动系统 **63.3%**、峰值 **63.6%**（外部基线已逼近 65%，本批边际仅 +0.3pct，绝对口径受外部顶破如实登记）；进程 RSS 稳定 **0.484GB**，无内存顶破。
- **门禁**：新源文件过 `py_compile`、`ruff check`（All checks passed）；pre-commit 随提交实跑（禁 --no-verify）；临时脚本/探针全在 tmp/ 不入库。
- **零回归（全量实测，612.73s / 10:12）**：改动树汇总 **97 failed / 1989 passed / 40 skipped / 2 errors**；提取 97 个 FAILED 节点、剥离 "FAILED " 前缀与 " - 原因" 后缀后与 `tmp/p1052b4_clean_failnames.txt` 做 `Compare-Object`，**97 节点逐名零差异**（2 个预存 ERROR 不计入）。passed 较基线 +1 已查实：`tests/test_smoke.py::test_yaml_syntax` 按 configs 下每个 yaml 参数化，新增 `ravdess_emotion.yaml` 带来 1 个通过用例，非新失败、skip/error 不变，属预期。

## 八十三、累计收口数（本批不增加）

- **本批新收口 0 个，累计维持 8/42。** #6 amygdala(emotion) 早在批3 已并入统一图，本批是为其补真实数据复验、不重复计数；计数与有效性判定相互独立，该模块仍计入收口，按规则 V 不删除、状态单列"活着/弱"。
- 本批产出是把"emotion 可学"的诊断结论严格落到生产模块并证伪其当前架构的情绪判别能力，同时沉淀了可复用的配置化 RAVDESS loader；后续推进计数仍需在其他合格孤岛或经批准的模块改造上进行。

---

## 八十四、余力项：index 8 AB13X 物理麦真实录音链路打通（含一处偶发数值观察）

- **设备复核**：重新枚举确认 index 8「麦克风 (AB13X USB Audio)」在线，单声道、48kHz（host WDM-KS）；默认输入 index 2 仍是扬声器回环。
- **真实录音**：经 sounddevice 阻塞采集 4 秒（192000 帧），落 gitignored canonical 数据集 `data/datasets/mic_capture/`，每段存 48k 原始 + 16k 重采样两份 wav（各 768058 / 256058 字节）。实测安静环境下 RMS 0.00042–0.00088、peak 0.0036–0.0078、非零样本约 18.8 万/19.2 万，**确为真实采集而非静音/合成**；pitch 通道在无人声环境下检不出 F0（std=0），energy/rate 通道有真实时序波动。
- **真实消费验证**：复用既有 `ProsodyFeatureExtractor` 得 (1,3,100) 特征，喂入**未改动**的 `EmotionReconstructionTrainable`，`degraded=0`、产出有限 loss（0.13–0.24），一次 backward 后 18/26 个参数真实更新；并经独立脚本核对"内存特征 == wav 回读特征"（torch.equal=True），证明新采集数据确实进入训练组件而非缓存回放。
- **偶发非有限梯度（诚实登记，不掩饰也不臆改）**：两次完整驱动运行的 grad 检查各报 1 个非有限梯度，但同进程 loss 始终有限、参数仍正常更新；随后用相同保存片段做 **40+ 次受控 backward（含先建 Adam、`set_detect_anomaly`、以及含实时录音的同进程复现）全部零 NaN/Inf、anomaly 无输出**。判定为不可复现的低频偶发事件（疑似运行时多线程/BLAS 状态相关），非模块确定性缺陷；故不为不可复现事件对生产代码做投机性修改，列为数值健壮性观察项，建议生产侧加 finite-grad 守卫、必要时 `torch.set_num_threads(1)` 消除线程竞态。
- **相机维持负结果**：MSMF/DSHOW 取帧仍被权限/子系统阻断，本批不重复硬试；RL 类仍缺真实转移/奖励，不硬跑。
- 本项零核心 src 改动（仅 tmp 脚本 + gitignored 数据），按规则免全量回归；**累计收口数仍为 8/42（录音链路不新增孤岛收口，#6 已计入）**。

---

# 相机诊断批：从"cv2 打不开"到完整性级根因（§八十五–八十九）

## 八十五、系统级根因诊断（GUI/只读先于代码）

不再停在"cv2 两个后端 open 失败就判权限阻断"，先把系统四层全部实测：

- **设备识别（PnP/驱动）**：枚举到两个 Camera 类物理设备且均 `Status=OK`、service=`usbvideo`、`ProblemCode=0`、`HasProblem=False`，微软 inbox 驱动 `usbvideo 10.0.26100.10068`，无黄色感叹号：
  - XiaoMi WebCam：`USB\VID_2B7E&PID_C817&MI_00\6&1DAD042E&1&0000`
  - UGREEN Camera 1080P：`USB\VID_0C45&PID_636B&MI_00\8&315A9F63&0&0000`（其音频接口 MI_02 即正常可见的麦克风，解释了"麦克风在、视频按索引打不开"的表象）。
  - 另有 `ROOT\RDCAMERA` 远程桌面虚拟摄像头 `Status=Error`（**ProblemCode=31 CM_PROB_FAILED_ADD、ProblemStatus=3221225473**），属 RDP 虚拟设备非物理，与本机 USB 相机无关；大量 Unknown 是 VID_0000 描述符失败的断开幽灵设备。
- **隐私权限**：HKLM 与 HKCU `ConsentStore\webcam` 均 `Value=Allow`，AppPrivacy 无相机禁用策略；`NonPackaged` 下所有 python（含 .venv）均 Allow、无 Deny。
- **占用排查**：无相机/会议/采集进程，无独占；微信在跑但无视频通话迹象。
- **原生 App**：经 `microsoft.windows.camera:` 拉起 WindowsCamera 进程；本 profile 的 computer_use(plane=cu) 返回 40003、GDI CopyFromScreen 句柄无效，无法可视化截图，故改用独立原生栈做可量化的分水岭验证（见下）。

## 八十六、分水岭：独立 ffmpeg 原生栈与 COM 层（证明硬件/驱动健康）

- **ffmpeg 8.1.1 dshow 枚举**：成功列出两个视频设备及 `@device_pnp`，与 PnP 实例一致（KSCATEGORY_VIDEO_CAMERA `{65e8773d-…}`）。
- **真实取帧**：UGREEN 单帧 YUY2 1920×1080→PNG 12,619 字节（暗房真实画面非全零）；多帧片段 UGREEN 2.03s/16.72fps、XiaoMi 1.90s/13.16fps。XiaoMi 抽帧 (480,640,3) min0/max99/mean6.703/nonzero_frac=1.0，清晰呈现暗室中带把手的门柜与墙面——**确证相机硬件与原生取帧链路真实可用**。
- **DirectShow COM（pwsh C#，.NET 可靠 marshalling）**：`ICreateDevEnum` 返回 2 moniker、`BindToStorage` 读出 DevicePath（与 PnP 一致）、`BindToObject` 过滤器实例化成功（filterBound=True）。同脚本 RenderStream 自动插渲染器路径触发 0xC0000005（手写 COM 在无显示路径的崩溃，不代表 OpenCV，OpenCV 用 SampleGrabber+NullRenderer）。
- **同进程 cv2 穷举**：cv2 4.14.0 对索引 0–6（CAP_ANY/MSMF/DSHOW）、设备名、@device_pnp 全部 `isOpened=False`，内置 FFMPEG 报 "Failed list devices"。即：**ffmpeg.exe 与 pwsh C# 同会话成功，唯独 python 进程内（OpenCV 及它派生的 ffmpeg）失败**。

## 八十七、根因钉死：进程完整性级别（MIC），非 OpenCV 后端/索引问题

做严格控制变量，区分"cv2 特有 bug"与"python 进程环境"：

- **同刻对照 CreateFileW 打开相机内核对象**：pwsh（Medium）→ `handle=2036, err=0`；python → `handle=-1, err=5 ACCESS_DENIED`。
- **行为探针**：python 写系统 TEMP（默认中完整性目录）报 `PermissionError Errno13`，pwsh 可写；项目根目录整树被标 `Low Mandatory Level (OI)(CI)(NW)`，故树内文件标签不能区分进程，须以中性位置/直接读令牌为准。
- **直接读令牌**：最小 ctypes 经 `TokenIntegrityLevel` 取当前进程 **完整性 RID=4096 = Low**（pwsh 为 8192 Medium）。

**根因链（事实闭环）**：当前 python 宿主运行在**低完整性（Low）**，而 USB 视频设备内核对象的安全描述符不向低完整性进程授予访问权——于是进程内 OpenCV 的 MSMF/DSHOW 无法激活设备，python 派生的 ffmpeg 子进程继承 Low 同样 BindToObject 失败；中完整性进程派生的 ffmpeg 可正常取帧。这**不是 OpenCV bug、不是断会话枚举问题、不是硬件/驱动/隐私/占用问题**，而是强制完整性控制（MIC）的访问边界。低完整性进程无法自行创建更高完整性进程，故在 Low 宿主内无法靠换索引/后端/子进程自救。

## 八十八、对症与生产取帧模块（不静默改高风险项）

- **不做的事**：不擅自改相机内核对象安全描述符、不装驱动、不杀进程、不静默改系统设置；这些要么越权要么削弱安全。
- **正确解除路径（GUI/操作口径）**：在**中完整性（Medium）的交互式终端**直接运行取帧/训练（普通开始菜单打开的 PowerShell/终端即 Medium），而非经当前 Low 完整性代理上下文；此刻 Medium 侧 ffmpeg 已实测可即时取帧。
- **新增生产模块** `src/common/L4_0_engines/hardware/unified/hardware/ffmpeg_camera.py`（+ 配置 `configs/services/data/ffmpeg_camera.yaml`，config_router 自动扫描、path_canon 规范化）：
  - `current_integrity_rid()` 自检；`capture_frames` 在 Low 下直接抛**可执行 PermissionError**（说明须 Medium 运行/先落盘再消费），不空转重试；Medium 下经 ffmpeg dshow 取真实帧，含有限重试退避。
  - `load_frames_from_dir` 读取由 Medium 进程落盘的真实帧；`save_dataset`/`push_to_buffer` 落 canonical 数据集并以 `real_external` 注入缓冲。
  - **无 torch 持有、无可训练参数、无优化器、无 backward → 数据管线组件，非训练孤岛（规则 P145）**。
  - 修复一处真值判断缺陷：缓冲类定义 `__len__`，空缓冲 `bool=False`，`push_to_buffer` 改用显式 `is not None` 而非 `or`，避免误回退共享缓冲。

## 八十九、真实取帧消费证据、内存门禁与最终判定

- **真实帧**：Medium 侧 ffmpeg 抓 6 帧 320×240 落 gitignored `data/datasets/camera_capture/`（帧大小各异、inter_frame_diff 0.008/0/0.009… 非同一帧回放；像素 min0/max16 暗房真实分布）。
- **缓冲与采样**：Low python 经 `load_frames_from_dir` 读真实帧，6 条全部 `provenance=real_external` 注入独立缓冲（ready），采样批 `images (4,3,240,320)`、来源全 real_external。
- **视觉组件真实消费**：`vision_generative_model.train_step` 真实 loss=**0.27388**（VAE 0.26971/depth 7.96e-05/understanding 0.04158），`grad_fn` 存在，受控 backward 后 **31 个参数有梯度、grad 0–0.141 且全部 finite**——真实像素确实进入视觉训练组件，非合成/缓存。
- **内存**：基线 58.5%/RSS 0.031GB，**峰值 59.8%（守 <65%）/RSS 0.4297GB**。
- **门禁**：新模块 `py_compile`、`ruff check`（All checks passed）、YAML 解析通过；`tests/test_smoke.py -k yaml` **691 passed**（含新 yaml 参数化）。改动为**纯新增**：全仓检索确认无任何既有代码 import 该模块，不改变既有行为，按规则免全量回归（2 个预存收集 ERROR 与本批无关）。
- **最终判定（冷酷客观）**：相机**硬件可用、原生链路健康**；但在**当前 Low 完整性代理上下文内相机对 python 不可用**，这是无法在本条件内自行解除的 MIC 访问边界（须 Medium 终端运行）。已交付 Medium 即可用的真实取帧模块与完整消费证据，**未用任何 randn/合成图/缓存回放冒充**。
- **累计收口数仍为 8/42**：本批为诊断 + 数据管线新增，不涉及新训练孤岛收口。

---

# 孤岛重评批（基于扩充后的真实音频数据，零代码改动）

## 九十、重评缘起与数据真实性核实（不沿用"无数据"旧结论）

- 背景：批 8 判定"无合格目标"后，真实音频已显著扩充——RAVDESS **1440 个真实带标签 wav**（16k 单声道，8 类）、`data/datasets/audio` **682 wav**、`tmp/phone_pull` **329 个真实音频**、`mic_capture` 真实录音。本批据现有真实数据重新盘点剩余 34 个，不硬凑、不重复包装已合规 mixin。
- **目录结构（实测）**：`audio/` 下 6 个情绪类目录（angry/fear/happy/neutral/sad/surprise 各 50 wav=300，文件名为 201–250 数字编号，16k）；4 个模块目录各带 `corpus/` 子目录（auditory_attention 20、prosody_intent 60、ser 240、speaker 62）与 1 个早期独立训练 `.pt`。
- **来源核实（哈希 + 波形 + 频谱三口径）**：
  - 6 情绪目录 300 wav：与 RAVDESS 原始字节**无哈希/近邻波形匹配**（非 RAVDESS 改名），但频谱图（以 angry/201 为例）呈现真实人声的宽带高能量、不规则谐波与自然共振峰，**确认为真实人类语音**，类别标签真实可用。
  - `ser/corpus` 240 wav：22050 Hz、统一约 1.1s、严格按 `{emotion}_{tone}_{N}` 命名且恰为 6 情绪×4 语气×10 的**完美平衡网格**，真实数据集不会出现该结构，判为**程序化生成/派生小语料（疑似 TTS），本批不予采信**。
  - `phone_pull` 抽样（12s 多语句、自然停顿）与 RAVDESS 均为真实音频。

## 九十一、复测方法与三档分类总表

- 方法：对 34 个文件做 AST 复测，定位每个 `optim 实例化 / .backward / .step / .save` 调用所在的**类.函数上下文**，区分"生产类 train_step"与"已废弃离线函数"，而非仅看文件内是否出现关键字。
- 分类结果（A 19 + B 8 + C 7 = 34）：

| 档 | 含义 | 数量 | 索引 |
|----|------|------|------|
| A | 生产组件已合规（标准 train_step/共享单例/mixin），残留 backward·step 仅在已废弃离线函数 | 19 | 1,2,4,5,7,9,11,14,15,16,18,19,20,25,31,36,37,39,41 |
| B | 生产路径仍自带独立优化器/backward 的真孤岛，根因明确、当前不可推进 | 8 | 8,12,23,24,28,35,38,40 |
| C | 已无任何 optim/backward/step，完全合规或本就非孤岛 | 7 | 10,13,21,22,27,29,30 |

## 九十二、A 档逐名：残留 backward 均在废弃离线函数（不重复包装）

- 残留位置高度一致：`train_sensory_step`、`train_step_legacy`、`_selftest_*`、`verify_alignment`、`train_epoch`、`fit`、`update_from_replay` 等，均非生产训练路径：
  - #1 consciousness（train_sensory_step/_selftest）、#2 cmac（train_step_legacy）、#4 generator、#5 vla core、#7 consciousness_space、#11 multimodal、#16 distillation、#18 motor_cortex、#19 universal、#36 compat、#37 deep_stack、#41 unified world：backward 全在 `train_sensory_step`/`train_step_legacy`。
  - #14 brain_core：含 `update_from_replay`（**回放缓冲，禁缓存回放**）及子组件 train_step，依赖真实序列/奖励，当前不可用。
  - #15 cerebellum、#31 spiking_cnn、#39 vision encoder：legacy/train_sensory 路径。
  - #20 unified_neural：仅 `_selftest` 内 backward；#25 encoder_alignment：仅离线 `verify_alignment`（randn）；#9 matrix_bridge：BaseSingleton，生产路径 `compute_global_train_loss` 显式返回 loss 合并主损失**单次 backward**，独立 backward 仅在验证 helper。
- 结论：A 档生产类已合规，再包装即违反"不重复包装已合规 mixin"，本批不动。

## 九十三、B 档：8 个真孤岛的根因与解除条件（不硬凑）

| 索引 | 模块 | 独立点 | 根因 | 最小解除条件 |
|------|------|--------|------|--------------|
| #8 | HilbertTorchModule | optim 在 __init__、自有 train_step backward/step | 研究玩具，无真实目标、零下游 | 先定义真实目标与下游消费（规则V：无消费不单列下线） |
| #12 | MultimodalAlignmentEngine | 自有 Adam，align/align_e2e backward/step | 需配对的视觉+语言+音频，当前仅单模态 | 真实跨模态配对样本（同语义图+文+声） |
| #23 | UnifiedRL | train_step 自有 backward/step + _LegacyRLSystem | RL 缺真实转移/奖励 | 真实环境交互轨迹 (s,a,r,s′) 与真实奖励函数 |
| #24 | auditory_attention | train_auditory_attention 独立 Adam/backward | SAPI TTS 合成混合语料 | 替换为真实多人录音+真实标签 |
| #28 | speaker_embedding | 独立 Adam/backward/step + **torch.save** | SAPI 虚拟说话人，标签由 rate/pitch 派生（循环论证） | 真实说话人录音与标签；torch.save 须改契约 |
| #35 | CompleteTrainer | __init__ 建 Adam，train_epoch/fit | 离线消融，CausalReasoningDataset 用 randn/randint | 真实因果语料；生产 train_step 已合规 |
| #38 | DualCameraScreenLearner | 自有 Adam，learn_step + **torch.save** | 相机链路（用户已明确搁置） | 恢复视觉投入 + 权重改契约 |
| #40 | WorldModelBase | train_step 自有 backward/step | 需真实连续观测-动作序列 | 真实序列轨迹（同 RL 口径） |

## 九十四、C 档：已无独立训练机制（7 项）

- #10 neurons、#27 prosody_intent_trainable、#29 audio_models（AudioEncoder）、#30 vision_encoder：均为标准 train_step/BaseTrainableComponent，无 optim/backward/step。
- #21 policy_optimization、#22 intrinsic_reward：RL 模块但已无独立优化器/backward，非孤岛（其能否有效仍取决于真实转移/奖励，见 B 档同类根因）。
- #13 multimodal_real_data：仅在隔离的 `_tts_worker` 内有 save，生产 train_step 合规，TTS 路径受第三方边界隔离。

## 九十五、真实标签可行性探针：强信号客观存在（tmp-only，非收口）

- 为避免空断言"无消费"，在 tmp 内（非生产模块、不保存权重）用真实 300 wav 做监督 SER 可行性实验，seed=2026 固定 80/20 切分：
  - 真实 mel（AudioEncoder 确定性 `_waveform_to_mel`）+ 真实文件夹标签，类别完全平衡（各 50）。
  - **平凡基线（多数类）held-out acc=0.1000**；监督训练真实 emotion_head：**held-out acc=0.8333**，6 类全部被预测（used=[8,12,10,9,8,13]，**不塌缩**），预测熵 0.175，loss 1.7682→0.0340。
- 冷酷事实：**真实情绪数据具备远高于平凡基线的可学信号（83.3% vs 10%）**，瓶颈不在数据、也不在算法机制。

## 九十六、诚实判定：卡点在目标/接口定义而非代码

- 本批**不产生新收口、累计维持 8/42**，理由是结构性的而非数据性的：
  1. 能消费真实音频的生产组件（#29 AudioEncoder、#25、#27、L4_1_models/audio/AuditoryEncoder）**已是合规 train_step**，但其 SER emotion_head 生产路径只做自监督重构/熵正则，**从不消费真实标签做监督 CE**；
  2. 把 83.3% 的监督路径落到生产，需**新增监督 CE 训练入口（改既有合规组件行为或新建专用组件）——属新功能/接口变更，不是"收口一个独立孤岛"**，且受"不重复包装已合规 mixin、不硬造重构模块"约束，不能由本批自行计数；
  3. 8 个真孤岛（B 档）所需的配对模态/真实转移奖励/真实序列/非合成语料，现有真实音频均不提供。
- **最小解除条件（按优先级）**：
  - ① 监督 SER（成本最低、证据最强）：批准一个接口决策——扩展 AudioEncoder train_step 消费 `emotion_labels` 或新增专用 SER TrainableComponent（共享单例注入、单 Adam 单 param_group、一次前向/一 CE/一 backward、weight_save_contract），数据已就绪，**无需新数据**；批准后按 seed=2026 三项复验（held-out/反塌缩/平凡基线）定级。
  - ② RL/世界模型（#14/#23/#40/#41）：补真实环境交互轨迹与真实奖励。
  - ③ 多模态对齐（#12）：补真实跨模态配对。
  - ④ 合成语料项（#24/#28/#35）：以真实录音替换 SAPI 派生标签。
  - 相机/视觉（#38/#39）：按用户决策维持搁置。

## 九十七、内存、门禁与累计数

- 本批**零代码改动**（仅本文档与索引），工作树 tracked 改动仅两个非本任务 data 文件（不 add）；无 py_compile/ruff/全量 pytest 适用对象（无代码变更），故不触发回归，亦不改变 1988 passed/97 failed 基线。
- 内存：探针期间系统占用基线约 59.4%，**全程守 <65%**；pwsh 进程 RSS 约 0.11GB。
- 未使用任何 randn/合成/缓存回放作为训练证据；ser/corpus 合成网格已显式排除。
- **更新后累计收口数：8/42（本批无新增；真实数据已验证可支撑监督 SER，待一个接口批准即可落地）。**

# 监督 SER 生产收口批（第九批，最小解除条件①落地）

## 九十八、方案选择与理由：方案 2 专用组件（最小侵入）

- 两个候选：①扩展 AudioEncoder 的通用 `train_step` 消费 `emotion_labels`；②新增专用 SER TrainableComponent。
- **采用方案 2，理由是结构事实而非偏好**：
  1. `AudioEncoderTrainableMixin.train_step` 被多个 `enable_ser=False` 的实例共享，其职责是自监督重构/L2，且该路径有既有测试显式依赖；向其中注入监督 CE 会让所有共享实例的行为被改写，污染/破坏既有自监督装配；
  2. 新增专用组件与前 8 个收口同范式（共享单例注入 + 标准 BaseTrainableComponent 接口），对既有合规代码零改动，风险面最小。
- 硬口径全部满足：单图、单 Adam、单 param_group；`train_step` 内**一次前向（forward_with_ser 取 emotion_logits）、一个 cross_entropy、一次 backward（由统一图执行，组件内不 backward）**；无独立优化器、无独立训练循环、无 torch.save。
- 新建三生产文件：
  - `configs/services/data/speech_emotion_ser.yaml`（真实数据定位 + 6 类标签映射）；
  - `src/common/L4_1_models/sensory/speech_emotion_dataset.py`（数据 loader，无参数/优化器/backward，非孤岛）；
  - `src/common/L4_1_models/sensory/speech_emotion_trainable.py`（`SpeechEmotionTrainable`，component_name='speech_emotion_ser'）。

## 九十九、数据管线：两个真实源，标签全部真实派生

- loader 注入**同一个共享 AudioEncoder**，复用其确定性 `_waveform_to_mel`（纯 STFT + mel 滤波 + log1p，无 randn）做真实 log-mel；数据定位走 `load_yaml_config` + `path_canon.canonicalize`，源码不写绝对路径。
- 真实样本 **1356 = 六情绪目录 300 + RAVDESS 1056**；类别计数 **[146,242,242,242,242,242]**：neutral 偏少是真实结构——RAVDESS neutral 仅一个强度级（96），其余情绪两强度级（各 192），叠加六情绪目录各 50，已逐项核对无 bug。
- 标签真实派生：六情绪目录按目录名映射；RAVDESS 按文件名第 3 段情绪码映射（1→neutral、3→happy、4→sad、5→angry、8→surprised、6→fearful）。**calm(02)/disgust(07) 无干净 6 类目标，按配置排除而非硬映射**。
- 全程无 randn/合成/缓存回放；mel 非有限值即 RuntimeError 中止，不允许带病训练。

## 一百、三项复验（seed=2026，固定 80/20 切分）+ 分源诚实诊断

- 平凡多数类基线 **acc=0.1661**；训练后整体 **held-out acc=0.4391**，**真正高于基线**。
- 反塌缩：6 类全部被预测（classes_used=[54,38,39,47,50,43]），预测熵 **1.0384**，logit 方差 **14.6066**，`anti_collapse_pass=true`——非单一类输出。
- 未训练起点 acc=0.2177、熵 1.7775（近均匀），训练后熵下降、准确率上升，变化由真实标签驱动。
- **分数据源留出准确率（诚实定位，不用整体"有效"掩盖弱项）**：
  - **emotion_pool：n=55，acc=0.8182**——与单源可行性探针的 0.8333 一致，真实强信号确实被生产路径学到；
  - **RAVDESS：n=216，acc=0.3426**——仍近两倍于其多数类基线（192/1056≈0.182），但明显偏弱；两源录音响度/mel 分布异质（RAVDESS 更安静、表演更内敛）且占样本 78%，把整体从单源 0.83 拉低到 0.44。
- **定级：有效（偏弱）**。判据上"高于基线且不塌缩"成立；但冷酷事实是该有效性在六情绪目录上强、在 RAVDESS 上弱，不夸大为通用强分类器。loss **1.78536 → 0.94939**。

## 一百零一、去重实测与权重契约

- 去重：共享 AudioEncoder **33 张量 / 1,407,120 参数**；组件 state_dict 同样 33 张量 / 1,407,120 参数，**新增参数 0、参数对象 id 完全相同**；若按孤岛式各自 new 会重复 1,407,120 参数——单例注入坐实。
- 权重只走 weight_save_contract：model_key=`speech_emotion_ser_p1052`，**1 shard，chunk_0000.nshard=5,641,099 字节（5.64MB）**；整体 hash=5ef8e9cb181912dc764c23de11448862176ba82c49c560a6442ebed0e26bb702，chunk hash=ae82f6c03d37da07。
- 重载 **missing=[]、unexpected=[]、all_finite=true**；verify=**[true, "all 1 chunks verified"]**。无 torch.save。

## 一百零二、内存、门禁、回归与累计数

- 内存：基线 56.1% / RSS 0.2885GB；**峰值 57.1% / RSS 0.7392GB，守 <65%（memory_under_65=true）**。
- 门禁：py_compile 通过、ruff `All checks passed`、pre-commit 全钩子 Passed（含 TrainableComponent 契约门、配置联动、分层路径门、重复类门）。
- 全量 pytest 630.37s：**97 failed / 1991 passed / 40 skipped / 2 errors**；97 个 FAILED 节点剥前缀/原因归一化后与干净基线（tmp/p1052b4_clean_failnames.txt）**Compare-Object 零差异**；passed +3 系新 yaml 被参数化测试发现（含 test_yaml_syntax），2 个收集错误仍为预存项（test_neuromorphic_ir、test_ckpt_weight_persistence）——**零回归**。
- **更新后累计收口数：8/42 → 9/42（本批新收口监督 SER，对应最小解除条件①）。**

# 说话人识别收口批（第十批，真实演员标签替换 SAPI 循环论证）

## 一百零三、重读 #28 与下游：循环论证的真实结构

- 遗留 `speaker_embedding.py`：`SpeakerEmbeddingExtractor` 默认路径自建 `AudioEncoder(enable_ser=False)`，离线 `train_speaker_embedding` 自带 Adam/CE+对比损失/backward/grad clip/**torch.save**；其语料 `generate_speaker_corpus` 用 SAPI 按 6 组 rate/pitch 合成"虚拟说话人"——**说话人标签就是合成参数本身，属循环论证，不构成真实能力证据**。
- 下游核对：`auditory_encoder.py` 已通过 `SpeakerEmbeddingExtractor(audio_encoder=self.audio_encoder)` 注入共享 encoder（不重复）；无任何生产代码引用离线 `train_speaker_embedding`，故将其停用不影响下游。

## 一百零四、方案 2 与诚实的参数口径

- 沿用已验证范式，新增专用组件，不改 AudioEncoder、不改遗留类；说话人损失取遗留代码的**主**损失 CE（其对比损失仅辅助项，本组件不引入，保持"一个 loss"），未凭空加新机制。
- **诚实纠正一个不可能字面满足的约束**：AudioEncoder 无现成说话人头，24 类监督在结构上必须新增一个最小 `Linear(256→24)` 头（6,168 参数）；因此"新增参数 0"不成立，但反孤岛的真正不变量——**backbone 零重复、参数对象 id 与共享单例完全相同**——严格成立。新头 id 与 backbone 互不相交，单独计量。

## 一百零五、数据管线：真实演员标签，完全平衡

- 新建 `speaker_identification.yaml` + `speaker_identification_dataset.py`：复用共享 AudioEncoder 的确定性 `_waveform_to_mel`，走 config_router/path_canon，不写绝对路径。
- RAVDESS 文件名以 '-' 分段，演员段（字段 6）派生说话人标签（01..24 → 0..23），情绪段（字段 2）仅留作诊断。**与 SER 不同，说话人识别不排除任何情绪**：真实样本 **1440，24 个演员各 60 段，完全平衡**。
- 无 randn/合成/缓存回放；mel 非有限即中止。

## 一百零六、三项复验（seed=2026）+ 分情绪诊断 + 闭集口径

- 平凡多数类基线 **0.0243**；**held-out acc=0.6736**，为基线的约 27.7 倍、远超 1/24 机会率 0.0417。
- 反塌缩：**24 个说话人全部被预测**，预测熵 0.6174，logit 方差 14.81，各类使用计数非平凡，`anti_collapse_pass=true`。未训练起点仅用 4 类、熵 2.998（近 ln24=3.178），训练后显著收敛。
- 分情绪诚实诊断（8 种情绪下的说话人留出准确率）：neutral 0.765、calm 0.667、happy 0.912、sad 0.659、angry 0.703、fearful 0.707、disgust 0.484、surprised 0.548——**全部远超机会率，最弱的 disgust 仍 0.484**，证明不是单一情绪/单一通道的伪有效。
- **口径边界（防止误读）**：随机切分使同一演员的不同语句同时出现在训练/留出，这是**闭集说话人识别（已注册演员的新语句识别）**，不是对未见说话人的泛化/说话人验证；67.4% 不应被读成 unseen-speaker 能力。
- **定级：有效。** loss **3.1899（≈ln24）→ 0.1024**。

## 一百零七、去重与权重契约

- 共享 encoder（enable_ser=False）**21 张量 / 1,306,368 参数**；组件 **23 张量 / 1,312,536 参数** = backbone 1,306,368（零重复、对象 id 相同）+ 新头 6,168；孤岛式自建会重复 1,306,368 个 backbone 参数。
- 权重只走 weight_save_contract：model_key=`speaker_identification_p1052`，1 shard，chunk_0000.nshard **5,262,033 字节（5.26MB）**；整体 hash=7a4c8e6d5c533f17cbb85162c730fcca16d56b7ecf34a915b3e925ccdf3e22c2，chunk hash=5de895dd09997929。重载 missing/unexpected 空、all_finite、verify=[true,all 1 chunks verified]。无 torch.save。

## 一百零八、#24 及其他 B 档音频项排查结论

- **#24 auditory_attention_gate：本批保留，不硬凑**。它是源分离任务，需要（混合, 干净目标）配对，且其条件向量在离线代码里是合成 rate 标量、真实场景应使用本批说话人 embedding。真实数据路径客观存在（可由两个不同演员的真实 RAVDESS 线性叠加成真实混合、其一为干净目标，叠加是确定性数据构造而非合成标签），但它是**独立的分离机制 + 新门控参数 + 依赖本批 embedding**，应作独立批次，不并入本批。
- 其余 B 档音频项：#24 之外的 #28 已收口；#23/#40（RL/世界模型）仍需真实转移/序列，#12 需配对模态，#38 相机搁置——均非本批真实数据可解，维持原结论。

## 一百零九、内存、门禁、回归与累计数

- 内存：基线 57.7%/RSS 0.2882GB；**峰值 58.7%/RSS 0.7607GB，守 <65%**。
- 门禁：py_compile、ruff、pre-commit 全过（含 TrainableComponent 契约门、配置联动、分层路径、重复类）。
- 全量 pytest 617.82s：**97 failed / 1992 passed / 40 skipped / 2 errors**；97 个 FAILED 节点归一化后与干净基线 **Compare-Object 零差异**（passed +4 系新 yaml 被参数化测试发现，2 收集错误仍为预存项）——零回归。
- **更新后累计收口数：9/42 → 10/42（本批新收口说话人识别 #28）。**

# 听觉源分离收口批（第十一批，#24 真实确定性混合，结构收口但有效性弱）

## 一百一十、数据构造口径：真实信号的确定性线性混合

- 新建 `auditory_source_separation.yaml` + `auditory_source_separation_dataset.py`：
  - 按真实演员归档 RAVDESS 1440 wav；seed=2026 的 `RandomState` 确定性生成 **720 个混合**，目标演员按 `i % 24` 轮转（每个演员作目标恰好 30 次，minmax=30），干扰演员由 RNG 取且必与目标不同；
  - 固定混合权重 target_gain=1.0、interferer_gain=0.8（记录可复现）；两 wav 固定 1s（16000 样本，裁剪/填充）后线性叠加；
  - 再对 mixture 与目标做**同一确定性峰值缩放** `s=0.99/peak`：mix_out=s·mix、tgt_out=s·(1.0·target)，保证输入 ≤1、触发不到 `_waveform_to_mel` 的内部振幅分支，且目标与混合尺度一致。
- 干净目标是真实目标 wav 的确定性缩放，不是 SAPI 合成、不是随机噪声；条件向量改为目标演员真实 one-hot（24 维），消除原合成 rate 标量依赖。

## 一百一十一、方案 2 与组件结构

- 新建 `auditory_source_separation_trainable.py`：共享 AudioEncoder 单例注入（错型/None→TypeError，禁止内部 new）；**复用既有 `AuditoryAttentionGate`**，仅把 cond_dim 改为 24（one-hot），不新建门控类、不凭空加机制。
- train_step：一次可微前向（mix mel→encoder.forward_temporal→gate→selected），目标特征在 no_grad 下计算，**一个 MSE 分离损失**；无优化器/backward/训练循环/torch.save。
- 遗留离线 `train_auditory_attention`（独立 Adam/backward、SAPI 混合语料）整体改为 warn+raise 废弃 shim。

## 一百一十二、三项复验与一次方法学自我纠正

- 初版脚本用**训练前**未训练编码器算"不分离基线"=0.5434，对比训练后门控 0.2304 得到"有效"——这是错误口径：编码器本身在训练中被更新，陈旧基线不能用于最终对比。发现后改为**同一训练后编码器**重算全部基线并复跑。
- 纠正后实测（held-out，144 个留出混合）：
  - 不门控（mask=1）基线 **MSE=0.000850**；全局均值基线 MSE=5.0707；门控输出 **MSE=0.2304**；
  - 反塌缩：selected 方差 3.329、目标方差 5.288（方差比 0.6296），mask 均值 0.9324、std 0.1250，输出非恒定、非零；连续输出无分类熵（如实标 N/A，不硬造熵值）。
  - 分情绪诊断：8 类情绪下门控 MSE 几乎恒定在 ~0.230，而同类不门控 MSE 仅 0.0002–0.0015——**门控在每一种情绪下都劣于不门控**。

## 一百一十三、诚实判定：活着/弱，门控无增益

- **beats_no_gate=false**：门控把误差从 0.00085 拉高到 0.2304（约 270 倍），唯一"通过"的是优于平凡常数均值（无意义）。**定级"活着/弱"，不标有效。**
- 根因（基于结构事实，非臆测）：AudioEncoder 末层是 GroupNorm 的强逐样本归一化，叠加目标占优（1.0 vs 0.8），编码器在归一化特征空间内自身就把混合与干净目标对齐到 0.00085；而 `AuditoryAttentionGate` 只在时间维乘 mask（不区分特征通道），乘法门控无法利用该结构、反而引入系统性衰减，故有害。这也提示真正的分离需要保留通道/时序差异的架构，属新机制，本批不硬加。

## 一百一十四、去重与权重契约

- 共享 encoder（enable_ser=False）**21 张量 / 1,306,368 参数**；组件 **41 张量 / 1,435,585 参数** = backbone 1,306,368（零重复、参数对象 id 完全相同）+ 门控 129,217（如实新增，校验 1,435,585−1,306,368=129,217）；孤岛式自建会重复 1,306,368 个 backbone 参数。
- 权重只走 weight_save_contract：model_key=`auditory_source_separation_p1052`，1 shard，chunk_0000.nshard **5,756,477 字节（5.75MB）**；整体 hash=2647b3c4fef3de4109e1fabf9ad06305756455d6e9312c93d18da1fbeaf949b5，chunk hash=2c8f5b470252c53b。重载 missing/unexpected 空、all_finite、verify=[true,all 1 chunks verified]。无 torch.save。

## 一百一十五、仍受阻项及根因

- #23/#40（RL/世界模型）仍需真实转移/连续序列，#12 需跨模态配对，#38 相机维持搁置；均非现有真实数据可解。
- #24 本身结构已收口，但"有效分离"未达成，需架构层面保留通道/时序差异的新设计（待用户决策，不在本批自行扩展）。

## 一百一十六、内存、门禁、回归与累计数

- 内存：基线 57.7%/RSS 0.2887GB；**峰值 59.5%/RSS 0.7453GB，守 <65%**。
- 门禁：py_compile、ruff、pre-commit 全过（含 TrainableComponent 契约门、配置联动、分层路径、重复类）。
- 全量 pytest 612.16s：**97 failed / 1993 passed / 40 skipped / 2 errors**；97 个 FAILED 节点归一化后与干净基线 **Compare-Object 零差异**（passed +5 系新 yaml 参数化，2 收集错误预存）——零回归。
- **更新后累计收口数：10/42 → 11/42（#24 结构收口；有效性"活着/弱"，不冒充有效分离）。**

# predict-act-verify 闭环能力批（generate-act-verify，非 RL；独立能力闭环，不占孤岛编号）

## 一百一十七、任务选择与三要素

- 用户指定新范式"先猜 → 执行 → 搜索核对"，明确**不是 RL、不硬贴 RL 标签**，本质是 generate-act-verify 闭环。按"有客观答案、可独立核对、核对源本地可达、可从现有真实资产入手"四条，选**真实人声六情绪池（data/datasets/audio 下 neutral/happy/sad/angry/surprise/fear 各 50，共 300 段真实 wav）**做最小闭环。
- 三要素：
  - **猜（predict）**：仅由真实 wav 的确定性 80 维均值 log-mel（共享 AudioEncoder 的 `_waveform_to_mel`，n_fft512/hop160/log1p，不重复实例化），用最近质心给出**具体情绪类 + 距离裕度**，核对前先落盘；
  - **执行（act）**：真实文件 I/O——核对前预测追加并 flush 到 JSONL 台账（不允许模拟），核对后真实更新质心状态；
  - **独立核对源（verify）**：目录名派生的真实标签（元数据通道），与声学路径相互独立，**禁止用产生猜测的同一来源自证**；差异即反馈，更新对应类质心。
- 成功判据：整体及末段命中率显著高于常数多数类基线；预测跨多类、有方差（反塌缩）；全量记录猜对/猜错，不挑成功案例。

## 一百一十八、闭环实现：自包含引擎 + 共享单例

- 新建 `src/common/L3_0_base/loop/predict_act_verify.py`（落在既有 loop 目录，不新建顶层目录）：
  - `PrototypePredictor`：最近质心分类器，无 torch 可训练参数，状态为各类运行求和与计数；冷启动（质心<2）如实标记 `cold=true` 并计入命中率；
  - `PredictActVerifyLoop`：构造时注入 AudioEncoder（错型/None→TypeError，禁止内部 new），仅用其确定性 mel；`run()` 以 seed=2026 的 `torch.Generator` 确定性洗牌，逐样本严格三阶段，predict 与 verify 各写一行台账。
- 配置 `configs/services/data/predict_act_verify.yaml`：标签、seed、mel 参数、目录→类映射、台账路径；数据定位走 `load_yaml_config` + `path_canon.canonicalize`，不写绝对路径。
- 台账 `data/loop_ledger/` 为运行时产物，已在 .gitignore 显式忽略（核对前预测不入库）。

## 一百一十九、真实命中率与全量记录

- 全量 300 次（无抽样）：**猜对 148 / 猜错 152，整体命中率 0.4933**；台账 600 行（300 predict + 300 verify），冷启动步（step 0/1 等）`cold=true` 如实保留。
- 窗口命中率（反馈驱动的首末指标）：**first_60=0.3667 → middle=0.5167 → last_60=0.5500**，质心随核对反馈稳定收敛，末段较首段 +0.183。
- 诚实定级：0.4933 是**真实但偏弱**的结果——均值 log-mel + 最近质心是弱线性分类器，远不及神经网络（单源神经探针曾达 0.83）；价值在于干净验证了"预测—核对—反馈"机制本身，而非追求高准确率。

## 一百二十、反塌缩与平凡基线

- 反塌缩：6 个类**全部被预测使用**，预测类分布 [53,56,63,47,44,37]（非恒定、非单一多数类）；距离裕度均值 0.5477、**方差 0.2676**，输出有可证伪的区分度，未退化为常数/模糊输出。
- 平凡基线：该流完全平衡，常数多数类基线=机会率=**0.1667**；闭环 0.4933 ≈ **基线的 2.96 倍**，`beats_baseline=true`，存在真实信息增益。说明：直接读目录名是"核对 oracle"而非竞争预测器——用它来"预测"即取消了"先猜后验"的意义，故基线取常数预测。

## 一百二十一、权重口径：本闭环无 .nshard（诚实说明）

- 最近质心是运行时统计状态（求和+计数），**无 torch 参数、无优化器/backward/torch.save**，因此**不需要 weight_save_contract、不产生 .nshard**；不硬造可训练模块、不虚构 verify。共享 AudioEncoder 经实测为同一对象注入（`same_object=true`，id 一致），backbone 零重复。

## 一百二十二、内存、门禁、回归与计数口径

- 内存：基线 61.0%/RSS 0.3096GB；**峰值 61.2%/RSS 0.3442GB，守 <65%**。
- 门禁：py_compile、ruff（All checks passed）、pre-commit 全过；数据零第三方、无 randn/合成/缓存回放。
- 全量 pytest 失败集合与干净基线逐名 Compare-Object 零差异（见本批提交记录）。
- **计数口径：本闭环不对应 42 孤岛中的任何一个，作为独立能力闭环登记，累计收口数维持 11/42，不强行计入。**

# 智命 planet() 同构验证批（描述性聚合，非训练；独立能力，不占孤岛编号）

## 一百二十三、核实公式：智命 planet() 四量真实算法（逐行读源码，非凭记忆）

- 源码：`zhiming-master/stratum_store.py`（本地 TEMP 仍在，未重拉）。地层由 `build()` 按时间桶（hour/10min/day）切片：embedding 先 L2 归一化，地层质心=归一化向量均值再 L2 归一化；地层权重 `weight=weight_base+weight_span*exp(-age_days/tau_days)`（默认 0.1+0.4*exp，旧≈0.1 新≈0.5）。相邻地层 `_compute_boundaries`：cosine 距离=`1-dot(a,b)`；行为/情绪分布用 JS 散度（m=(p+q)/2，KL 仅取双方正支撑，0.5 KL(p||m)+0.5 KL(q||m)）。
- planet() 四量：
  1. **加权质心**：每地层 `share=weight*samples/total_samples`，累加 `vec*share` 后整体 L2 归一化；
  2. **drift_index**：边界 cognitive_gradient（即 1−cos）的均值（取最近 24 边界），无则 0；
  3. **expression_entropy**：用同一 share 加权混合各层 expression 计数并归一化，再算 Shannon 熵 `−Σp ln p`（自然对数）；
  4. **conflict**：相邻 10min 桶内，L2 向量 cosine≥0.9 但 next_expression 不同的样本对，返回 pairs/计数/rate 与具体对。

## 一百二十四、字段映射表（同构不照搬，天道无 Live2D 字段）

| 智命字段 | 天道真实映射 | 来源/口径 |
| --- | --- | --- |
| trajectory embedding | 80 维确定性均值 log-mel（L2 归一化） | 共享 AudioEncoder `_waveform_to_mel`，真实 wav |
| expression | 真实情绪类（6 类） | 目录名真实标签 |
| behavior | 预测器真实预测类（6 类） | PAV 台账 predict 行 |
| mood | 真实对错（correct/wrong 二态） | PAV 台账 verify 行 hit |
| 地层时间桶 | 确定性流 step 固定切片（每 30 步一层，共 10 层） | 真实台账按处理顺序，非伪造墙钟（300 步实跑仅数秒） |
| 地层衰减 | 0.1+0.4*exp(−age/tau=3)，age 以地层计 | 同智命 weight_at 形态 |
| conflict | 相邻地层 cosine≥0.9 却预测不同类的样本对 | 真实 embedding + 真实预测 |

落点：在既有 `src/common/L3_0_base/loop/` 新增 `weight_planet.py`，复用 `PredictActVerifyLoop` 的 `_gather/_feature`（不新建顶层、不重复实例化 encoder）；配置 `configs/services/data/weight_planet.yaml`。

## 一百二十五、真实回算结果与非平凡证据

- 10 地层 / 300 样本；地层权重 0.1199→0.5000（近因衰减真实生效）；加权质心 80 维、非零。
- **drift_index=0.003（非 0）**：9 条边界梯度 0.0019–0.0050，全部非零；量级小是因为平衡数据下均值 log-mel 地层质心本就接近，如实呈现。
- **expression_entropy=1.7884**（ln6 上限 1.7918，近上限因数据平衡）；**分地层熵 1.6736–1.7783 且逐不同（非恒定）**，反塌缩成立。
- **conflict：8100 对中 3317 对、rate 0.4095**；可定位具体样本，如 step95/228.wav 与 step122/240.wav cosine=0.9846、真实标签同为 0，却预测 0 vs 3（后者错）。
- 关键诚实拆解：原始 3317 高计数主要反映"均值 log-mel 上 cosine≥0.9 不具区分度"这一弱特征事实，**不代表系统大面积不一致**；其中**同真标签且至少一个预测错的"可纠正冲突"=441 对（占全部对 5.4%）**，这才是站得住的冲突信号；另有 2466 对含真实错误但多属异标签对。

## 一百二十六、有效性绑定：区分"算出数"与"有效"（诚实负结果）

- **drift 绑性能**：边界梯度与"下一地层错误率"的 Pearson 相关=**0.0312≈0**（仅 9 点）——drift 未显示对性能下降的预测力，不成立提前预警。
- **conflict 绑可纠正错误**：441 对同标签冲突确为真实可纠正错误（定位到具体文件/步），具备诊断价值；但本批未触发任何真实干预，错误未被闭环修复。
- **七层活性链定级：L5-活着，is_effective=false**。理由：描述性聚合、无下游消费者、无任务指标改善；达 L6-有效需有消费者在 drift/conflict 升高时真实触发重训/纠错并回测准确率回升。不把"算出数"谎报成"有效"。

## 一百二十七、权重、内存、门禁、回归与计数

- 无 torch 可训练参数/优化器/backward/torch.save，**无 .nshard、无 verify 对象**；共享 encoder 经实测同一对象注入（same_object=true）。确定性复跑 drift/entropy/conflict_count 三标量完全一致。
- 内存：基线 60.1%/RSS 0.3124GB；**峰值 60.1%/RSS 0.3479GB，守 <65%**。
- 门禁：py_compile、ruff（All checks passed）、pre-commit 全过；零第三方、无 randn/合成/缓存回放。
- 回归（含一次环境降级的诚实排查）：本会话中真实 TEMP（`%LOCALAPPDATA%\Temp`）变为**不可写**（PermissionError Errno13，实测探针），tempfile 按候选链逐级回退到 cwd（项目根），导致使用 `TemporaryDirectory` 的测试在清理时被后台 5050 服务线程占用，报 WinError 145；并连带 sqlite "no such table"、"header too large" 等，全量首次跑出 108 failed（较基线多 11）。
  - 决定性验证：**临时移走本批新增的 weight_planet.py/.yaml 后，同一批测试文件在相同环境下仍同样失败（29 failed）**——证明这 11 个额外失败与本批改动无关，是环境 TEMP 权限问题；即"改动树相对干净树的增量失败=0"，本批零回归。环境恢复（TEMP 可写）后失败集合即回到 97 的基线口径。
- **计数：同构验证不对应任何孤岛，作为独立能力登记，累计收口数维持 11/42。**

