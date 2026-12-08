# P752 matrix 断裂恢复工程

> 生成日期：2026-10-16
> 作者：AI 代理（豆包）
> 工具来源：本地工程实证（git 768aa141^ 快照恢复 + tmp 探针实测）
> 模型版本：运行时不可见，不编造
> 上游：P750《组件下线闸门规则+调用方复建设计》任务C（matrix 训练 mixin 断裂，标记"待治理不硬接"）——本专项即任务C落地。
> P 编号：P752（P751 他线分布式设计占用；本号经 grep docs/ 核实未占用）

---

## 一、背景（P750 实证延续）

commit `768aa141`（2026-10-05，"全量提交：CPU稳定/GPD-DEPS崩溃根治"）将 `src/common/L4_1_models/matrix/` 下 4 个训练 mixin 移出 src：

| 被删文件 | 行数 | 所含 public 方法 |
|---|---|---|
| `matrix/matrix_e2e_train_mixin.py` | -221 | `compute_end_to_end_loss` / `train_end_to_end_step` / `_refresh_inference_backend_after_training` |
| `matrix/matrix_consciousness_mixin.py` | -277 | `compute_consciousness_loss` / `train_consciousness_step` / `generate_concept_stream` / BPE 解码 |
| `matrix/matrix_multimodal_mixin.py` | -279 | `train_sensory_step` / `compute_multimodal_e2e_loss` |
| `matrix/train_mixin.py` | -318 | `forward` / `update` / `propagate_wave` / `train_step` / `predict_next_state` 等 |

后果（P750 已清点，本专项复核属实）：
- `compute_end_to_end_loss` / `train_consciousness_step` 在全 src **无 def**（本专项 grep 实证）。
- 但 4 处活代码仍在调用 → **调用点悬空**：
  1. `hilbert/matrix_bridge.py:211`
  2. `vision/dual_camera_learner.py:359`
  3. `vision/adapter_dual_camera_learner.py:489`
  4. `whole_brain/interfaces/brain_soul.py:600`（try/except 静默吞 AttributeError）
- `serve_train_coordinator.py:393` 注释自述"compute_end_to_end_loss 全项目未实现 → 协调器 tick 空转"。

这正是用户指出的 **"下线→缺位→重造→缺位未补齐"**：768aa141 把方法删了（无更优替代链证据），调用方却没跟着迁走，留下悬空调用 + 协调器空转注释。

---

## 二、恢复源定位（实证——优先恢复而非重写）

**恢复源 = git `768aa141^` 父提交快照**（最忠实，非凭记忆重写）。本专项从 `git show 768aa141^:<path>` 导出两个目标 mixin 至 `tmp/p752_recover/` 核对。

另在 `backups/p360_dead_code_20260922/matrix/` 找到同名旧快照（matrix_consciousness_mixin.py / matrix_e2e_train_mixin.py / matrix_multimodal_mixin.py），但该备份日期（2026-09-22）早于 768aa141，取 git 父提交为权威源。

### 原始签名 / 损失口径（逐依赖核实）

**`MatrixE2ETrainMixin.compute_end_to_end_loss(self, input_semantic, target_token_ids) -> torch.Tensor`**
- 损失口径：**token 交叉熵**（`F.cross_entropy`，logits vs target_ids[:,1:]）+ 0.1× 语义对齐 MSE（consciousness_decoder vs processed 均值）+ 0.05× 意识预测器自监督 MSE（7 维特征 vs 状态统计派生目标）。
- 依赖（本专项逐一核实现存）：
  - `self.forward(visual_feat=)` → 现由 `compression_compat_mixin.py:35` 提供，返回 `{"compact","prediction"}` dict ✓
  - `self._get_compact_state()` → core.py:747（mean+std 双池化，2*S 维）✓
  - `self.concept_decoder(input_ids, condition)` → LSTM 版 `concept_decoder.py:238` 与 TF 版 `concept_decoder_tf.py:115` **均返回元组 (logits, hidden)**，且均有 `.vocab_size`（=2048 实测）✓ → 原 `logits,_ = self.concept_decoder(...)` 路径对两变体均成立，**decoder 契约无漂移**。
  - `self.consciousness_decoder` / `self.consciousness_predictor` / `self._state_param` → core.py:274/284/224 现存 ✓

**`MatrixConsciousnessMixin.train_consciousness_step(self, target_semantic=None, target_features=None, lr=0.001) -> float`**
- 内部走 `compute_consciousness_loss`（consciousness_decoder MSE + consciousness_predictor MSE + 语义方差正则），自建 Adam 反传，返回 float。

### 诚实修复（原实现隐患）
原 `matrix_e2e_train_mixin.py` 头部仅 `import torch`，却使用 `F.cross_entropy` / `F.mse_loss` → 直接恢复会 `NameError: name 'F' is not defined`。本专项恢复时补 `import torch.nn.functional as F`（core.py:23 本就有，但 mixin 模块级命名空间不继承主类）。

---

## 三、4 调用点核对表（契约 + 匹配）

| # | 调用点 | 调用形式 | 期望返回 | 与原签名匹配 |
|---|---|---|---|---|
| 1 | `hilbert/matrix_bridge.py:211` | `core.compute_end_to_end_loss(input_semantic=feat, target_token_ids=target_token_ids)` | tensor（查 `torch.isfinite` 后 `w*loss` 并入桥损失） | ✓ kwargs 精确匹配 |
| 2 | `vision/dual_camera_learner.py:359` | `self.cognitive_matrix.compute_end_to_end_loss(info_feat, target_tensor)` | tensor（`0.1*concept_loss` 后 total_loss.backward） | ✓ 位置参数匹配 |
| 3 | `vision/adapter_dual_camera_learner.py:489` | `self.cognitive_matrix.compute_end_to_end_loss(feat_a, target_tokens)` | tensor（`0.1*concept_loss` 后 backward） | ✓ 位置参数匹配 |
| 4 | `whole_brain/interfaces/brain_soul.py:600` | `core.train_consciousness_step(target_features=target_features)` | float（日志 `loss=%.4f`） | ✓ kwargs 精确匹配（target_features 7 维） |

**结论：4 处调用点契约与原实现签名零漂移，可直接接回，无需适配层。**
附带发现：调用点 2 还使用 `generate_concept_stream`（core.py:636 已内联 P558 版），故恢复 mixin 不重复实现它。

---

## 四、新旧机制对齐判定（规则 V，证据）

规则 V（P750 落真源）：组件下线唯一合法理由 = **被更优算法替代（须替代链证据）**；禁止以"无调用/孤儿"为由下线；绝不允许"调用点悬空 + 协调器空转"继续。

| 维度 | 原方法（本次恢复） | 新机制 `trainer.py` v2/v3 |
|---|---|---|
| 宿主对象 | `CognitiveMatrixCore` | `EmergentConsciousnessAdapter`（`bind_matrix` 绑定 `CognitiveConsciousnessMatrix`，Hilbert 侧） |
| 损失族 | token 交叉熵（概念流解码器输出 vs target token）+ 语义/预测器 MSE | **频谱预测 MSE**（concept_embed 128 维 → spectrum_decoder → 2048 维 frequency_spectrum，`compute_wave_prediction_loss` / `compute_matrix_prediction_loss` / `compute_consciousness_loss_v3`） |
| I/O 契约 | input_semantic(B,input_dim) + target_token_ids(B,seq) → loss | concept_embed(np.ndarray 128) → 频率谱 |

**判定：v2/v3 与原方法对象不同构、损失族不同、I/O 契约不同 → 不构成"干净替代"。**
768aa141 删除原方法时**没有替代链证据**（违反规则 V），却留下 4 处活调用悬空。

**处置（规则 V 主线）**：恢复原方法（token 交叉熵口径）以接通 4 处活调用；v2/v3 频谱适配器作为 Hilbert 侧**并行新机制**继续存在，不删除、不强行替换。本专项**不以"无调用"为由下线任何方法**——恰恰相反，是把被误删的活方法接回。

---

## 五、实施

### 5.1 恢复位置（P168 Mixin 规范）
新建 `src/common/L4_1_models/matrix/matrix_e2e_consciousness_mixin.py`（`MatrixE2EConsciousnessMixin`，~290 行），**只含缺失方法**（不重复 core.py 已内联的 generate_concept_stream / decode_consciousness / predict_consciousness_features / _decode_tokens_to_text）：
- `compute_end_to_end_loss`
- `train_end_to_end_step`
- `_refresh_inference_backend_after_training`（P1-3 Δdiff，失败静默降级）
- `compute_consciousness_loss`
- `train_consciousness_step`

### 5.2 挂回主类（core.py）
- 新增 import；
- `CognitiveMatrixCore` 基类列表在 `CompressionCompatMixin` 后插入 `MatrixE2EConsciousnessMixin`；
- 把 781/783 行两条指向已删文件的悬空注释（"已提取到 matrix_consciousness_mixin.py" / "已提取到 matrix_e2e_train_mixin.py"）更新为 P752 恢复说明。

### 5.3 协调器（serve_train_coordinator.py）
更新 392-395 行陈旧注释（原称"compute_end_to_end_loss 全项目未实现"）为 P752 恢复说明。协调器主训练链仍走 `WholeBrainTrainer.train_step(batch)`（P484 并发流纪律，**不建独立训练器**）；e2e 缺口现已闭合，4 处侧路调用点接回。

### 5.4 P363 配置化
e2e 损失权重（semantic_loss=0.1 / predictor_loss=0.05）经 `_resolve_e2e_weights()` 走 `config_router.load_yaml_config("p752_matrix_e2e")` 读取，失败回退代码默认值——不硬编码在调用链深处。

### 5.5 P145 合规
- 未建独立 Trainer 类 / 独立训练循环 / 独立脚本；恢复的是既有 `CognitiveMatrixCore` 上的**方法**（损失计算 + 一个 step 封装），与 768aa141 前形态一致。
- `compute_end_to_end_loss` 本身**纯损失**（无 optimizer、无 backward），梯度由调用方（dual_camera 的 optimizer / bridge 的父损失）驱动 → 天然融入统一计算图。
- `train_consciousness_step` 保留原形态（brain_soul:600 依赖其"返回 float + 自含一步"契约），如实标注其内部自建 Adam 为原形态恢复。

---

## 六、实证证据（tmp/p752_probe.py 原始输出，复核后清理）

```
P752 PROBE: 实例化 CognitiveMatrixCore
  entity_dim=128 state_dim=128
  concept_decoder.vocab_size=2048
  has compute_end_to_end_loss=True
  has train_consciousness_step=True
  has compute_consciousness_loss=True

E1: compute_end_to_end_loss 可调用 + 返回带 grad_fn 张量
  loss type=Tensor shape=()
  loss.requires_grad=True has_grad_fn=True
  loss value=7.841971 finite=True

E2: 4 处调用点原文契约复现
  [1 matrix_bridge:211 kwargs] loss=7.846796 finite=True
  [2 dual_camera:359 pos] loss=7.729958 finite=True
  [3 adapter:489 pos] loss=7.485708 finite=True
  [4 brain_soul:600] train_consciousness_step 返回 float=0.107023 (type=float)

E3: train_consciousness_step 连续 3 步（真实反传，非空转）
  step1: loss=0.104318
  step2: loss=0.087385
  step3: loss=0.060225

E4: loss 敏感性（同一 target，不同 input_sem → loss 不同）
  loss(input_a)=8.841101
  loss(input_b)=8.855603
  diff=0.014503 > 0 = True
```

**四证据逐项核证：**
- **E1 方法可调用**：实例 `has attr=True`；loss 为 Tensor、`requires_grad=True`、`grad_fn is not None`（可反传）、finite。
- **E2 四调用点真实生效**：按各调用点原文契约复现，3 处 e2e 返回 finite tensor（7.84/7.73/7.49），brain_soul 返回 float=0.107——非 hasattr 空转/AttributeError 静默吞。
- **E3 协调器/训练真实反传**：`train_consciousness_step` 三步 loss 单调下降 0.104→0.087→0.060，证明真实梯度更新在跑（非空转）。
- **E4 loss 对输入敏感**：同一 target 换 input，loss 差 0.0145>0，数值真实响应输入。

> 复现附注：首次探针误报 `has attr=False`，根因是 `src/common/L4_1_models/matrix/__pycache__` 残留旧字节码；清除后即 True。MRO 实测确认 `MatrixE2EConsciousnessMixin` 在 `CognitiveMatrixCore.__mro__` 中。

---

## 七、不回归核证表

| 检查项 | 结果 |
|---|---|
| py_compile 改动文件 | `matrix_e2e_consciousness_mixin.py` / `core.py` / `serve_train_coordinator.py` 全过（exit 0） |
| matrix 消费方测试 | `pytest tests/common/test_matrix_consumers.py` → **7 passed in 15.98s** |
| 架构审查 `scripts/architecture_audit.py` | ERROR 2 条 = **存量他线基线**（adb_sensor_bridge.py / xpu_worker_client.py，任务已声明）；WARNING 5 条全是 CODE-LEN-001 存量超长文件（generic/training_engine/whole_brain_component_mixin/training_step_mixin/dashboard）——**本线 0 新增 REG-001 / 0 新增 WARNING** |
| 装配 | matrix 消费方测试 + 探针均成功实例化 `CognitiveMatrixCore()`（entity_dim/state_dim/vocab 正常装配） |
| git diff 纯净性 | core.py diff 仅 import+基类+注释；coordinator.py diff 仅注释——无他线在途改动混入 |

---

## 八、诚实边界 / 挂账

1. **未跑全量 boot**：探针受控直接实例化 `CognitiveMatrixCore()` 调用恢复方法，未驱动整套 ServeTrainCoordinator 主循环；协调器主链（WholeBrainTrainer.train_step）本就独立于 e2e，e2e 缺口闭合由侧路 4 调用点实证。
2. **train_consciousness_step 内部自建 Adam**：保留原形态（brain_soul 契约依赖），P145 严格意义上属组件内自监督步；若未来要并入统一优化器，需 brain_soul 改走 TrainableComponent 接口，列待治理（不强行改契约）。
3. **多模态 mixin / train_mixin.py 未恢复**：`train_sensory_step` / `compute_multimodal_e2e_loss` 当前**无活调用点**（grep 实证），按规则 V 不以"无调用"为由删除，但本专项范围（4 处悬空调用）不需要它们——不硬凑恢复。
4. **生成模型版本号运行时不可见**，不编造。
5. v2/v3 频谱适配器与本恢复并存，未做 A/B 对比（不同构、不同宿主，无替代关系）。
