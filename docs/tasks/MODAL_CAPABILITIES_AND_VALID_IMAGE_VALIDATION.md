# 全脑模型四项模态能力与「有效图片生成」验证专项文档

> 面向：全脑模型模态链路研发/复盘
> 日期：2026-08-24
> 范围：图像理解、视频理解、图像生成、视频生成四项能力的组件/实现/权重状态 + 本次「有效图片」验证结论 + 为何用单独小模型验证

---

## 一、背景：全脑模型与四项能力

### 1.1 全脑模型架构定位

- 遵循 **三才四层** 架构，**魂层聚合壳** [whole_brain/README.md](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/README.md)：核心原则「**魂不造零件，只组装**」，物理实现在 `src/common/` 各层，本层仅薄壳重导出与聚合编排。
- 全脑唯一主模型规范名：**CognitiveMatrixCore / BrainSoul**。主前向入口为 [BrainSoul](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/interfaces/brain_soul.py)，生命周期 `awaken()/think()/learn()/daydream()/sleep()`，并暴露 `get_weights()/set_weights()/save_consciousness()/load_consciousness()`。核心物理实现在 [core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py)。
- 脑区权威装配：[cognitive_matrix_assembly.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml)（23 脑区、84 组件）；运行时装载参数见 [brain_assembler.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/brain_assembler.yaml)；权重约定见 [weight_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/weight_registry.yaml)。

### 1.2 四项能力的可训练/权重状态总览

| 能力 | 主组件/文件 | 类型 | 权重状态 |
|------|------------|------|----------|
| 图像理解 | vision encoder、统一视觉系统、实时视觉编码 | 感知/编码 | `active`（有权重，如 multimodal_encoder） |
| 视频理解 | optical flow、video stream、JEPA、VideoDirector | 感知/编码 | `active` |
| 图像生成 | ImageDecoder（模型侧）/ image_render（系统侧） | 生成 | **随机初始化，未进主训练路径** |
| 视频生成 | VideoDecoder（模型侧）/ video_render（系统侧） | 生成 | **随机初始化，未进主训练路径** |

> 关键点：**理解侧已有可用权重；生成侧（模型侧自持生成器）当前权重随机、尚未真正训练**。这正是本次验证要回答"模型侧重生成能力是否成立"的原因。

---

## 二、图像理解（Image Understanding）

感知编码 → 高级皮层 → 注意力门控 → 多模态汇聚链路：

- 视觉编码器（视网膜→V1）：[encoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/world_model/component_set/perception/vision/encoder.py)、components 变体 [encoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/components/perception/vision/encoder.py)、`sensory.vision_encoder.VisionEncoderL425`（装配 `weight_source: modal_vision`）。
- 统一视觉系统 [system.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/unified/vision/system.py)。
- 视觉认知桥接 [bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/visual/cognitive/bridge.py)。
- 实时轻量视觉 `RealTimeVisionEncoder` + 4D 融合 `MultimodalCognitiveMatrix`：[multimodal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/variants/multimodal.py)。

**状态**：理解侧已接入真实权重（`multimodal_encoder.pt` 377.7MB，active），属于可用的感知能力。

---

## 三、视频理解（Video Understanding）

- 光流（运动估计）：[flow.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/world_model/component_set/perception/optical/flow.py)、components 变体 [flow.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/components/perception/optical/flow.py)。
- 视频流处理 [processor.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/video/stream/processor.py)。
- 视频导演闭环 `VideoDirectorClosedLoop`：[director_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/video/director_loop.py)。
- JEPA 视觉编码（顶叶联合皮层预测编码）：[encoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/world_model/component_set/perception/jepa/encoder.py)、`cognitive.jepa.world_model.jepa_encoder.JEPAEncoder`。

**状态**：与图像理解同属感知/编码侧，接入真实权重，可用。

---

## 四、图像生成（Image Generation）

全脑采用 **双轨** 架构（出口 A = 系统侧渲染桥，出口 B = 模型侧自持生成器）。

### 4.1 出口 A：系统侧渲染桥（真实扩散，但默认关闭）

- [image_render.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/image_render.yaml)：默认 `enabled: false`。
- `provider` 可配：`local_stub` / `local_sd15`（本地 Stable Diffusion v1.5，真实扩散生成）/ `seedream_api`（火山引擎）。

### 4.2 出口 B：模型侧自持生成器（weight 随机、未训练）

- [image_decoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/multimodal/image_decoder.py)：`ImageDecoder(nn.Module, BaseModule)`，场景 latent → 图像。结构为 `MLP 扩展 → reshape → ConvTranspose2d 逐级上采样 → Tanh`；默认 `latent_dim=128, hidden_dim=512, image_size=64, channels=3`。
- 提供 `train_loop_consistency_loss()`（解码图像 → 感知编码回 latent → MSE 循环一致损失）。
- 附注：`PaintingClosedLoop`（[cognitive/painting/loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/painting/loop.py)）是「生成→执行→感知→评估→修正」的自主绘画闭环，走三线验证（KG+TF+NN 评估器 + 光流场修正），**不是** diffusion 路径。

**权重状态**：`_init_weights()` 用 `xavier_uniform_(gain=0.01)` / `kaiming_uniform_(a=0.01)` 随机初始化；虽在 `brain_trainable_components.yaml` 登记 `enabled: true`，但注释表明「声明可训练但尚未进主训练路径」——主训练 `run_unified_step` 真实覆盖仅 `four_head_attention` / `cognitive_matrix_core` / `consciousness_global_space` / `jepa_world_model` 四类（约 3.5M 参数），**该生成器未实际训练**。

---

## 五、视频生成（Video Generation）

同样双轨。

### 5.1 出口 A：系统侧渲染桥

- [video_render.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/video_render.yaml)：默认 `enabled: false`；`provider` 为 `local_ffmpeg`（帧序列合成视频）/ `external_video_api`。

### 5.2 出口 B：模型侧自持生成器（weight 随机、未训练）

- [decoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/multimodal/decoder.py)：`VideoDecoder(nn.Module)`，意识态 → 帧序列 `[B, T, 3, H, W]`；支持 `audio_condition`（音频生视频）与 `image_condition`（图生视频，轻量 `image_encoder` 用 `AdaptiveMaxPool` 保留空间位置以区分运动方向）。默认 `state_dim=256, num_frames=8, output_size=(32, 32)`。
- 同文件还定义 `VisualDecoder`、`TextDecoder`、`AudioDecoder` 及 **`MultiModalDecoder`**（一次前向解码文本/视觉/音频/视频四模态），`DecoderPipeline` 串成编码→解码完整管道。
- **权重状态**：无显式初始化，使用 PyTorch 默认随机初始化，未进入主训练路径。

---

## 六、diffusion / flow-matching 在项目中的真实定位

这是个容易混淆点，需区分三层：

1. **模型侧自持生成器（出口 B）未用 diffusion/flow-matching**：`ImageDecoder`/`VideoDecoder` 均为纯 MLP + ConvTranspose 上采样，无任何噪声调度/扩散步概念。
2. **diffusion/flow-matching 组件库存在，但用于「世界模型状态预测」而非像素生成**：`diffusion/sana_optimizer/flow_matching.py` 的 `FlowMatchingPredictor` 预测 `v = dx/dt`，Euler 确定性采样（20→28 步 ≈ 10 步 DDPM），脑功能写作「Sana Flow Matching 状态预测（替代扩散，确定性采样）」。权重用 `RandomState(42)*0.02` **随机初始化**。相关：`fusion.py`（AdaptiveFusionModulator）、`attention.py`（FlowStateAttention）、`spatial_encoder.py`（GLUMBConvStateEncoder）、`condition_enhancer.py`（FlowConditionEnhancer）。
3. **魂层下 scheduler/solver/dit 为从 Sana-main / ABot-World 提取的纯采样器/库**：`whole_brain/solver/variants/sa_solver.py`（SASolver + NoiseScheduleVP，VP 型前向 SDE，纯采样器无参数）、`dit/variants/sana_dit.py`（SanaDiTBlock 等，`nn.Parameter` 随机初始化）。

> **结论**：全脑当前没有"已训练、可用于图像/视频像素生成"的 diffusion/flow 权重；真正的 diffusion 生成（SD）走的是默认关闭的系统侧渲染桥。

---

## 七、本次「有效图片生成」验证专项

### 7.1 问题

用户要求验证模型**能否生成"有效、可辨识"的图片**，而非"能生成一张图就算成功"。若生成的是无效/塌缩输出，"能生成"便无意义。

### 7.2 实验设置

- 数据集：**本地合成可辨识形状图**，28×28 灰度、10 类图形（圆/方/三角/圆环/十字/X/横条/竖条/菱形/L 形），带随机平移/缩放/抗锯齿/高斯噪声。**本地生成，不依赖外部模型、不联网下载 MNIST**（避免 MNIST 下载中断）。
- 架构：两个模型共享同一小型 UNet（base=24），仅训练目标不同：
  - **Flow Matching**：预测速度场 `v`，Euler ODE 确定性采样。
  - **DDPM**：预测噪声 `ε`，DDIM（eta=0）确定性采样。
- 预算完全一致：1200 样本、30 轮、batch 256。
- 对照基线：`REAL`（真实图）/ `NOISE`（随机噪声）/ `UNTRAINED`（未训练模型）。

脚本：[_tmp_image_train_verify.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_image_train_verify.py)；出图脚本（免重训）：[_tmp_make_compare.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_make_compare.py)；产物目录 `scripts/out_image_verify/`。

### 7.3 量化结果（最近模板距离越小越接近真实）

| 基线 | 最近模板距离 | 类别覆盖 | 说明 |
|------|-------------|---------|------|
| REAL | **4.71** | 10 类全 | 参照基准 |
| NOISE | 29.07 | — | 纯垃圾 |
| UNTRAINED | 14.90 | — | 能"生成"但无效 |
| **Flow 训练后** | **7.22** | **5–7 类** | **有效、可辨识、多样** |
| **DDPM 训练后** | **11.05** | **1 类** | **严重坍缩到单一类别** |

- **Flow**：最近模板距离 14.90 → 7.22，贴近真实 4.71；MMD≈0.02；`poolstd` 0.31 贴近真实 0.37。→ 生成的是**有效图形**。
- **DDPM**：训练 loss 最低（0.098），但最近距离 11.05、MMD≈0.19、仅覆盖 1 类（三角形），**几乎完全坍缩**。→ **loss 低 ≠ 生成有效图片**。

### 7.4 可视化对比

[compare.png](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/out_image_verify/compare.png)（五组，每组 3×3）：

1. REAL — 清晰可辨的圆/方/三角/十字/菱形等。
2. NOISE — 纯随机噪点。
3. UNTRAINED — 未训练模型输出，仍为乱噪。
4. TRAINED–Flow — 能看清的菱形/三角形/星形等结构，**且多样**。
5. TRAINED–DDPM — 几乎退化为均匀灰块/噪点，**看不出有效形状**。

### 7.5 结论

**在相同算力/预算下，Flow Matching 能生成有效、可辨识、多样化的图片；DDPM 即便训练 loss 最低，实际产物也坍缩成单一模式，属"看似在生成、实则无效"。** 这印证了此前合成数据对照（Flow 5 步 MMD≈0.0008 vs DDPM 50 步 MMD≈0.1514）的结论。对本地、受限算力场景，Flow 更合适。

### 7.6 运行设备与 GPU（XPU）加速实测

- **初版脚本将设备硬编码为 CPU**：`DEVICE = torch.device("cpu")`，故此前验证全部在 CPU 上完成；GPU 未被调用，**并非机器无 GPU**（`torch.xpu.is_available()=True`、`device_count=1`）。
- **原代码存在设备 bug，无法直接跑 GPU**：`timestep_embedding` 的 `freqs` 建在默认 CPU，与 xpu 上的 `t` 相乘即报 `Expected all tensors to be on the same device`；`uncond_grid`、DDPM 的 `_abars`、`save_grid_row` 的 `sep` 等也默认落在 CPU。
- **已做设备无关化改造**：`DEVICE` 改读环境变量 `DEVICE`（默认 `cpu`），输出目录读 `OUT_DIR`（默认 `out_image_verify`）；所有涉及设备创建的张量改为跟随模型/输入设备。
- **微基准训练步实测（batch=256）**：CPU 726.9 ms/step，XPU 221.8 ms/step，**XPU 快约 3.3 倍**。① 修正了"小任务 GPU 不划算"的错误假设——本机 CPU 偏慢，GPU 在小张量上仍明显占优。
- **XPU 完整重跑**（`DEVICE=xpu`、`OUT_DIR=out_image_verify_xpu`）：结果与 CPU 一致并稳定出图——Flow 最优最近距离 7.12 / MMD 0.019 / 覆盖 6 类 / 30 轮 46.6s；DDPM 最优最近距离 11.31 / MMD 0.187 / 覆盖 2 类 / 30 轮 32.2s（坍缩）。产物 `scripts/out_image_verify_xpu/`。

> **结论**：GPU（XPU）在本次验证中不仅可用，而且显著更快；整套验证已在 GPU 上端到端稳定复现。对本机「CPU+GPU+NPU 协同」目标，生成类任务应优先让 GPU 参与。

### 7.7 验证脚本如何运行（设备 / 输出目录环境变量）

`_tmp_image_train_verify.py` 与 `_tmp_gpu_bench.py` 均支持用环境变量切换设备与产物目录，**无需改代码**：

| 环境变量 | 作用 | 默认值 | 示例 |
|---------|------|--------|------|
| `DEVICE` | 训练/采样设备 | `cpu` | `xpu` |
| `OUT_DIR` | 产物输出目录（`compare.png`、`model_*.pt`） | `out_image_verify` | `out_image_verify_xpu` |

```powershell
# CPU 验证（默认）
python scripts\_tmp_image_train_verify.py

# XPU 加速验证，产物单独存放
$env:DEVICE="xpu"; $env:OUT_DIR="out_image_verify_xpu"; python scripts\_tmp_image_train_verify.py

# 仅复现 CPU vs XPU 单步耗时对比
python scripts\_tmp_gpu_bench.py
```

- 设备自动探测：脚本仅在有对应设备时切换（如 `torch.xpu.is_available()`）。手头无 XPU 的机器会自动回退到 CPU，逻辑不变。
- 临时脚本处置：`_tmp_gpu_bench.py` 为**性能复现基准**（证明 XPU 更快、且模型可在 GPU 上正确前向/反向），与 `_tmp_image_train_verify.py` 一并**保留**，以便随时复跑 CPU/XPU 对比；两者均以 `_tmp_` 前缀标识为验证用临时代码，不代表生产管线。

---

## 八、为何本次验证用"单独小模型文件"，而非直接用全脑权重/生产权重文件

### 8.1 核心区分

全脑模型的**"生产权重文件"**（由 `weight_registry.yaml` 管理，如 `core_model`、`multimodal_encoder` 等）与本次验证产出的 **`model_flow.pt` / `model_ddpm.pt` / `model_untrained.pt`** 是两回事。后者**不是全脑权重**，只是这个小实验的**检查点**，用于免重训地复现 compare.png。

### 8.2 为什么必须用"单独小模型"来验证

1. **全脑生成模块尚未真正训练**：`ImageDecoder` / `VideoDecoder` 权重随机初始化，虽登记可训练但未进 `run_unified_step` 主训练路径。**在未训练的产线权重上无法验证"是否有效"。**
2. **受控对照需要只有单一变量**：要回答"Flow 还是 DDPM 能生成有效图"，必须让网络容量、预算、任务完全一致，**仅训练/采样目标不同**。全脑模型含上百组件（多模态融合、注意力门控、世界模型等），会引入海量混杂变量，无法归因。
3. **算力与本地约束**：全脑模型太庞大，本地 CPU 上反复重训不可行；24-base 小 UNet 秒级训练，符合「不升级硬件、全本地运行」的约束。
4. **验证产出的是"架构决策证据"而非"权重产物"**：本次要回答的是"是否应在全脑生成链路采用 Flow Matching"这一**决策问题**，证据是量化指标与对比图；而不是产出全脑的生产权重。因此单独建一个小模型以最小成本拿到干净的证据。

### 8.3 一句话回答

> "为什么需要单独模型文件来验证？"——因为全脑模型的生成组件**还没训练、太重、且混杂太多变量**；用一个独立的小 UNet 做**单一变量的对照实验**，才能干净地证明"Flow 生成有效图、DDPM 坍缩"。产出的 `model_*.pt` 只是这个小实验的**检查点（可复现证据）**，**不是**全脑的生产权重文件。当决策落地后，才把选定的算法接入全脑的 ImageDecoder / VideoDecoder，进入真正的训练管线、产出全脑权重文件。

---

## 九、视觉特征↔语义特征对齐，与视觉↔生成的关系

本节回答两个关联问题：**视觉特征如何与语义/语言特征对齐**，以及**视觉理解与图像生成、视频生成有什么关系**。核心结论：**视觉与语义因「共享潜空间」而对齐；视觉理解与图像/视频生成是「同一潜空间的两端」**——理解是压缩（感知→latent），生成是解压（latent→像素），并靠"再感知"校验闭环。

### 9.1 视觉特征与语义特征如何对齐

对齐不是单一动作，而是**维度 → 融合 → 监督 → 验证**四层机制。

#### 9.1.1 前提：维度对齐（先让两者"能比"）

不同感官原始维度不同（视觉 512、音频 384、触觉 128…），必须先投影到统一隐藏维 256D。[AlignFC](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/core/align_fc.py)（特征对齐全连接层）实现任意输入维度 → 统一 256D，并配 `align_and_normalize()`（L2 归一化）与 `compute_alignment_score()`（余弦相似度打分）。这是所有后续对齐的前提层。

#### 9.1.2 核心：跨模态注意力把视觉"翻译"进语义流

真正的语义融合在 [MultiModalWorldModel](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/language/multimodal/transformer.py)（多模态统一架构 v20.0）：

```
视觉256D + 音频256D + 语言256D
   → CrossAttention（vis_to_lang / vis_to_aud / aud_to_vis）  三模态互相关注
   → fusion_proj  768D → 256D
   → LSTM 时序建模
   → fused_state [256D]
```

视觉经 `vis_to_lang` 注意力被语言流吸收；`LanguageProjector` 又把语言模型隐藏态投影到与视觉同维的 256D，实现"画面↔文字"双向进入同一空间。**`fused_state` 即视觉与语义共同落脚的共享嵌入。**

#### 9.1.3 监督：对比对齐 + 反向识别，把两者硬拉近

[ModalityAlignTrainer](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/modality_align_trainer.py <!-- 死路径治理核查 -->)（P80/P81）对每个激活感知模态逐模态计算：

- **跨模态对齐 loss**：`1 − cos(modal_sem, text_sem)` —— 让"听到/看到的脉冲特征"与对应文本语义余弦接近。
- **反向识别 loss**：`audio→文字`=反向 STT、`glyph→文字`=反向 OCR —— 模型须能从感知特征中唤醒文字表征。
- **TTS 半环 loss**：`文字→语音特征包络` MSE（P80-TTS，频谱域折中）。

其配对数据**全部自产**（SAPI5 合成音频 + PIL 系统中文字体渲染字形），满足 L10/L12（零网络、零第三方权重）硬约束。另有 [CrossModalAlignment](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/multimodal/concept/graph/fusion/cross/modal/alignment.py) 维护 TEXT-VISUAL / VISUAL-AUDIO 等六对可学习对齐矩阵（对比学习风格更新），神经层 [NeuroVAE](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neuro/vae.py) 用 `L_visual(z_neuro, z_visual)` 把大脑神经态对齐到视觉潜空间。

#### 9.1.4 验证：对齐是否收敛

[ChineseMultimodalAligner](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/types/language/chinese/multimodal/aligner.py) 对音/形/意/象形四模态向量构造两两余弦相似度矩阵，算平均 `alignment_score`，用 `ALIGNMENT_THRESHOLD=0.7` 判定是否收敛到同一概念。

> **一句话**：视觉经 `AlignFC` 统一维度 → 经 `MultiModalWorldModel` 被 `fused_state` 吸收成语义 → 被对齐/反向识别 loss 硬拉近 → 用 `alignment_score` 验证收敛。

### 9.2 视觉与图像生成、视频生成的关系

**关系是"同一潜空间的两端"**：视觉理解是压缩器（感知→latent），图像/视频生成是解压器（latent→像素），两者共享同一 latent/fused_state，并靠"再感知"校验。

```
图像/视频 ──视觉编码──> latent(64/128) / fused_state(256) ──解码──> 图像 / 视频
        (理解/压缩)             共享潜空间              (生成/解压)
               ▲                                        │
               └──────── 再感知校验（感知loss/导演闭环）◄─┘
```

#### 9.2.1 生成即理解：视觉理解本身就是生成能力

[GenerativeVisionEncoder](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/vision/generative/vision/encoder.py)：`Image → Encoder → latent_z(64D) → Decoder → reconstructed_image`，**潜空间 z 就是视觉理解本身**——能重建图像 = 看懂了本质。`to_hilbert_concepts(z)` 把视觉向量直接转成语义概念概率分布注入意识空间。理解/生成共用同一 64D latent。

#### 9.2.2 潜空间复用：生成器用"感知编码器"的空间

- [ImageDecoder](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/multimodal/image_decoder.py)：输入 **scene latent**（世界模型/想象力产出的语义向量）→ 出图；`train_loop_consistency_loss(latent, encoder)` 把"解码出图 → 感知编码回 latent → MSE"闭环。**这就是感知与生成之间 latent 复用的直接证据。**
- [VisualDecoder](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/multimodal/decoder.py)：`fused_state → RGB帧`，训练 loss = MSE + **感知 loss**（用 `visual_encoder` 中间层特征做匹配），直接拿视觉编码器中层特征对齐生成帧。

#### 9.2.3 一个意识态出多模态

`MultiModalWorldModel` 把视觉/音频/语言融合成唯一 `fused_state(256D)`；[MultiModalDecoder](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/multimodal/decoder.py) 从这一个状态**同时**解码文字/画面/声音/视频（含 `text_to_visual`/`visual_to_text` 跨模态注意力 + `modality_gate` 门控 + 跨模态一致性 loss）。完整闭环在 `DecoderPipeline`：视觉编码 → 世界模型 → fused_state → 多模态解码。

#### 9.2.4 视频生成的"再感知闭环"

[VideoDirectorClosedLoop](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/video/director_loop.py) 为"脑内预演 → 操控做片 → 感知 → 评估 → 修正"闭环：先用 `VideoDecoder + latent` 脑内预演目标分镜（见 `_render_target`），做出帧后**重新感知**，用当前时间线 vs 预演分镜的帧级差距（光流/色差/运动）判定收敛。[VideoFlowToActionMapper](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/components/perception/flow/to/video_action.py) 再把"目标分镜帧 − 当前帧"的时序差异换算成补拍/修正/加特效的剪辑动作。**在这条链路里，视觉既是生成输入条件，又是生成质量的裁判。**

#### 9.2.5 双轨：模型侧 vs 系统侧

- **出口 B · 模型侧自持生成器**（`ImageDecoder`/`VideoDecoder`，torch 可训练）—— 与视觉理解**紧耦合**，共享上述 latent/fused_state。
- **出口 A · 系统侧渲染桥**（[ImageRenderBridge](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/image_render_bridge.py) / [VideoRenderBridge](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/video_render_bridge.py)）—— 把全脑场景**转成提示词**后交给外部工具（local_sd15 / seedream / ffmpeg）合成，与视觉理解的耦合较淡。

这与第八节一致：**模型侧生成器复用视觉潜空间、当前仍未训练**——也正因如此，验证"是否有效"需另用单独小模型做受控对照（见第七、八节）。

---

*相关文件：`configs/common/weights/weight_registry.yaml`、`configs/services/training/unified/brain_trainable_components.yaml`、`configs/model/cognitive/cognitive_matrix_assembly.yaml`、`src/common/L4_1_models/diffusion/sana_optimizer/flow_matching.py`、`src/common/L4_1_models/multimodal/image_decoder.py`、`src/common/L5_2_services/multimodal/decoder.py`、`src/common/L4_1_models/core/align_fc.py`、`src/common/L4_0_engines/language/multimodal/transformer.py`、`src/common/L4_0_engines/cognitive/modality_align_trainer.py <!-- 死路径治理核查 -->`、`src/common/L4_1_models/vision/generative/vision/encoder.py`、`src/common/L4_1_models/cognitive/video/director_loop.py`*
