# P573 PixelUMM 视觉接口统一专项

> **状态**：进行中
> **侧别**：模型侧
> **类型**：能力增强

> 背景链：P239（TrainableComponent 视觉区域）→ P561（感知层打通）→ 本专项（2026-10-09 吸收 PixelUMM encoder-free 模式：patch/tubelet + 单层线性投影直连主干）
> 参考依据：PixelUMM（NVIDIA nv-tlabs × University of Waterloo，arXiv:2609.38597，2026-10-01 HF 放权重；抖音视频分析来源）
> 数据产物：本专项不产出独立数据文件，活性验证脚本 `tmp/verify_p573_pixel_interface.py`（一次性，可重跑）
> 影响范围：`src/common/L4_1_models/sensory/vision_encoder.py` + 补丁文件 + `configs/model/brain_regions/vision.yaml` + `configs/model/module_registry/sensory_perception.yaml`

## 一、问题背景

### 1.1 现状

`src/common/L4_1_models/sensory/vision_encoder.py` 的 `VisionEncoderL425`（C2 组件）当前视觉入口为重型 CNN/ViT/ResNet 前端（`_build_cnn_model / _build_vit_model / _build_resnet_model`），另有一条 `input_projection` 捷径（展平整图 `image_size²×3 → feature_dim` 单层 Linear，仅 enable_decoder 时构建）：

- **重型前端**：CNN/ViT/ResNet 理解表征，与生成侧（vision_generative_model 的 VAE latent）是**双表征**——理解一套、生成一套，接口不统一
- **flatten 捷径**：整图展平单层投影，无空间结构（patch 概念缺失），图像稍大则第一层参数爆炸（64×64×3=12288 维输入）
- **视频无统一接口**：视频编码在 `L4_1_models/vision/video_encoder.py` 的 `SpatiotemporalPatchEmbed`（3D 卷积 tubelet），与图像编码器接口分裂

### 1.2 参考机制（PixelUMM 核心模式）

PixelUMM（Pixel-level Unified Multimodal Model）的关键架构决策：**抛弃独立视觉编码器**，图像/视频直接 patch 化后经**单层线性投影**进入共享 backbone，理解与生成共用同一套像素接口。

| 机制 | PixelUMM 做法 | 算法等价 | 项目收益 |
|------|--------------|---------|---------|
| 图像 patch 化 | 16×16 patch → 单层线性投影 | 无位置偏置的 patch embedding | 消除 CNN/ViT 前端与 backbone 的表征鸿沟 |
| 视频 tubelet | 4 帧 × 16×16 tubelet → 同一投影 | 时空 patch 统一 | 图像/视频同一接口，接口统一 |
| encoder-free | 无独立视觉编码器 | patch→Linear→主干 | 理解/生成共用同一像素表征（消除双表征） |
| 共享解码 | 理解生成共用解码器 | 已有 decoder 重建链路可直接消费 | 与现有 encode_flat/decoder 链路天然兼容 |

### 1.3 吸收边界（明确不做什么）

- **不引入 PixelUMM 权重**（只吸收架构模式，权重为 NVIDIA 许可资产）
- **不替换现有 CNN/ViT 前端**（补丁式旁路，配置 enabled=false 时零回归）
- **不做 Mixture-of-Transformers**（共享注意力+任务专属参数属 MoT 专项候选，本专项只落接口层）

## 二、L0 查重结论（2026-10-09 实测）

```bash
python scripts/check_function_mapping.py -q "PixelUMM"           # ❌ 无
python scripts/check_function_mapping.py -q "pixel interface"    # ❌ 无
python scripts/check_function_mapping.py -q "tubelet"            # ❌ 无
python scripts/check_function_mapping.py -q "linear projection"  # ❌ 无（无同概念条目）
```

`configs/model/module_registry/quick_reference.yaml` 中无 pixel/patch 接口统一类条目。`SpatiotemporalPatchEmbed` 已有 3D 卷积 tubelet（视频侧），但其属卷积嵌入且服务 CVideoEncoder，与本专项"单层线性投影直连"概念不同，不重复、可互补。

**结论**：无重复实现，扩展 `VisionEncoderL425` 现有类（不新建独立模块）。

## 三、算法设计

### 3.1 接口契约

补丁给 `VisionEncoderL425` 实例附加 `pixel_interface` 子模块与 `encode_patches()` 方法：

- 输入图像 `(B, 3, H, W)` 或视频 `(B, 3, T, H, W)`（H=W=image_size）
- 输出特征向量 `(B, feature_dim)`，与现有 `encode_flat()` 输出同形同语义，可直接喂 `feature_projection/feature_norm/decoder` 链路
- 对外接口签名不变（forward/extract_features/encode_flat 不动），新增能力纯附加

### 3.2 模块结构（补丁式扩展，规则 G）

```
src/common/L4_1_models/sensory/
  ├─ vision_encoder.py                            ← 主类 VisionEncoderL425（__init__ 末尾调用接入函数）
  └─ vision_encoder_pixel_interface_patch.py      ← 新建补丁（PixelPatchInterface + 接入函数）
```

### 3.3 核心组件：PixelPatchInterface

```python
class PixelPatchInterface(nn.Module):
    """PixelUMM 模式像素接口：patch/tubelet + 单层线性投影。

    图像: (B,3,H,W) → unfold 为 N 个 patch_size² patch → Linear(patch_dim, feature_dim)
         → patch 均值池化 → (B, feature_dim)
    视频: (B,3,T,H,W) → 按 tubelet_frames 分组（组内帧均值）→ 同图像路径
    """
```

机制链（前向）：
1. **patch 化**：`unfold` 切 16×16 patch（尺寸不足整除时边缘裁剪，日志警告）
2. **tubelet 化**（仅视频）：T 维按 tubelet_frames 分组，组内均值 → 时空 patch
3. **单层线性投影**：`Linear(3×patch_size², feature_dim, bias=True)`，PixelUMM encoder-free 核心
4. **池化**：patch 维均值 → 全局特征向量（与 encode_flat 输出契约一致）

### 3.4 接入路径

原链路（不动）：
```
image → preprocess → CNN/ViT/ResNet → feature_projection → feature_norm
image_flat → input_projection → feature_projection → feature_norm → decoder
```

像素接口主路径（enabled=true，默认）：
```
image (B,3,H,W) ─┐
                 ├→ PixelPatchInterface → (B, feature_dim) → feature_projection → feature_norm → decoder
video (B,3,T,H,W)─┘   (encode_patches)

image_flat (B, image_dim) → reshape(B,3,H,W) → encode_patches   ← encode_flat 实际路由
```

`encode_flat()` 检测到 `pixel_interface` 存在时优先走 patch 路径；`input_projection` 仅在 enabled=false 回退时使用。

`patch_size / tubelet_frames / enabled` 三个超参数从 `vision.yaml → pixel_interface` 段读取，禁硬编码。

## 四、配置注册（L1）

`configs/model/brain_regions/vision.yaml` 新增顶级段（不破坏现有 vision_generative_model / language_branch 段）：

```yaml
pixel_interface:
  enabled: true         # 默认开启：像素接口为 encode_flat 数据流主路径（本能设计）
  patch_size: 16        # 图像 patch 边长（PixelUMM 对齐）
  tubelet_frames: 4     # 视频 tubelet 帧数（PixelUMM 对齐）
```

> **设计决策（2026-10-09 v1.1）**：初版按补丁惯例默认关闭，经评审修正为默认开启——本补丁不改 forward 主路径、纯附加，默认关闭反而造成 L6"活着"断点（组件注册但不在数据流里）。开启后 `encode_flat()` 优先路由到像素接口，`input_projection` 整图展平投影降为历史回退路径；回退方式 `enabled: false`。

读取入口：`common.L2_0_tools.config.config_router.load_yaml_config("vision", required=False)`，补丁惰性读取，配置缺失/加载失败时跳过接入 + 日志警告（不崩溃）。

## 五、装配证据（L4）

| 装配点 | 证据 |
|--------|------|
| 补丁接入 vision_encoder.py | 主文件 `__init__` 末尾 `extend_vision_encoder_with_pixel_interface(self)` |
| 配置可读 | `vision.yaml → pixel_interface` 段，config_router 真实接口读取 |
| 训练图保留 | PixelPatchInterface 为 nn.Module 挂到 encoder 实例属性，参数纳入模块参数树，由 WholeBrainTrainingEngine 统一驱动 |
| 推理路径保留 | forward/encode_flat 签名不变，新增 `encode_patches()` 纯附加 |

## 六、消费方（L5）

| 消费方 | 接入点 | 状态 |
|--------|--------|------|
| `WholeBrainTrainingEngine` | 经 VisionTrainableComponentMixin 统一训练，encoder 参数树含 pixel_interface | 已接入（P239） |
| 统一训练推理循环 | `encode_flat` 现有消费方；`encode_patches` 为同契约新入口 | 本专项新增 |
| 训练监控 | `get_pixel_interface_stats()` 暴露投影范数/patch 数统计 | 本专项新增 |

## 七、验证计划

| 验证项 | 命令 | 通过标准 |
|--------|------|---------|
| 语法编译 | `python -m py_compile src/common/L4_1_models/sensory/vision_encoder.py src/common/L4_1_models/sensory/vision_encoder_pixel_interface_patch.py` | 无 SyntaxError |
| 运行时活性 | `python tmp/verify_p573_pixel_interface.py` | enabled=false 时无 pixel_interface 属性（零回归）；enabled=true 时图像/视频输入输出 shape 正确、梯度可反传 |
| 集成验证 | `python scripts/ci_health_check.py` | ALL PASS |
| 架构审查 | `python scripts/architecture_audit.py` | 无新增 WARNING |
| 循环依赖 | `python scripts/detect_circular_deps.py` | 0 SCC |
| 接线冲突 | `python scripts/detect_wiring_conflicts.py --strict` | CRITICAL=0 |
| 目录冗余 | `python scripts/check_directory_redundancy.py --strict` | 无新增 |

## 八、合规自查

- **L0 查重**：四关键词全无命中，✓
- **L1 注册**：vision.yaml 新增 pixel_interface 段；sensory_vision_encoder 已在 `sensory_perception.yaml` 注册，本次补充描述
- **L2 编排**：PixelPatchInterface 是 nn.Module，由主循环经 encoder 同步调用，禁独立线程，✓
- **L3 接线**：补丁单向依赖主类（patch → VisionEncoderL425），无反向，✓
- **L4 装配**：主文件 `__init__` 末尾调用接入函数，✓
- **L5 消费**：WholeBrainTrainingEngine + encode_patches 同契约入口，✓
- **L6 活着**：真实前向+可反传，禁回退模拟；enabled=false 时显式不接入（非伪装）
- **规则 G 行数**：补丁文件 ≤500 行、每行 ≤100 字符；补丁命名 `原名_扩展名_patch.py`，✓
- **规则 M P编号**：P573（`allocate_p_number.py --next` 实测分配），✓
- **文档-代码真伪一致性**：所有引用路径（vision_encoder.py / config_router / vision.yaml / sensory_perception.yaml / video_encoder.py）写入前已用 Read/Glob 核实存在，✓

## 九、风险与回退

| 风险 | 缓解 |
|------|------|
| patch 线性投影表达力弱于 CNN | 符合 PixelUMM 结论（主干足够深时接口可极简）；encode_flat 路由切换影响训练分布，属显式设计决策 |
| 图像尺寸不被 patch_size 整除 | 边缘裁剪 + 日志警告，不崩溃 |
| 回退 | `vision.yaml → pixel_interface.enabled: false` 即完全回退（不接入，encode_flat 走 input_projection 历史路径） |

## 十、变更历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-10-09 | 初版：PixelPatchInterface 补丁 + vision.yaml pixel_interface 段 + 注册描述更新 |
| v1.1 | 2026-10-09 | 默认关闭改为默认开启（本能设计修正）；encode_flat 真实路由到像素接口（数据流主路径），input_projection 降为回退；活性验证脚本 v2 增至 7 项（含重建链路梯度验证） |
