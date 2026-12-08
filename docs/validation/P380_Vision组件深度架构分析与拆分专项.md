# P380 - Vision 组件深度架构分析与拆分专项

> **日期**：2026-09-23
> **问题**：VisionGenerativeModel 太复杂（7个Mixin，2080行），一个组件干了所有视觉的事

---

## 一、现状分析

### 文件结构

| 文件 | 行数 | 功能 |
|------|------|------|
| video_advanced_mixin.py | 479 | 高级视频功能 |
| vision_generative_model.py | 430 | 主模型（调度器） |
| video_generation_mixin.py | 364 | 视频生成 + VAE编解码 |
| vision_trainable_mixin.py | 321 | 训练逻辑 |
| vision_generation_mixin.py | 220 | 图像生成 |
| vision_localization_mixin.py | 141 | 视觉定位（深度估计） |
| vision_understanding_mixin.py | 125 | 视觉理解（概念识别） |
| **总计** | **~2080 行** | **7 个 Mixin 叠加** |

### 为什么这么复杂？

**根因：一个组件干了所有视觉的事！**

| 功能 | 应该是独立组件吗？ | 现在在哪 |
|------|------------------|---------|
| VAE 编码/解码 | ✅ 通用，应该共享 | video_generation_mixin.py 里 |
| 图像生成 | ✅ 独立组件 | vision_generation_mixin.py |
| 视频生成 | ✅ 独立组件 | video_generation_mixin.py |
| 视觉定位（深度估计） | ✅ 独立组件 | vision_localization_mixin.py |
| 视觉理解（概念识别） | ✅ 独立组件 | vision_understanding_mixin.py |

**问题：**
1. 7个 Mixin 叠在一个类上，继承链太长
2. train_step 是个大调度器，不知道该走哪个分支
3. VAE 是通用功能，却放在视频 Mixin 里
4. 输入格式不统一（图像/视频/平铺向量都要处理）

---

## 二、拆分方案

### 原则：通用下沉，特定独立，组合拼接

```
┌─────────────────────────────────────────┐
│  共享层（下沉）                          │
│  ├── VAEEncoder (通用VAE编码)          │
│  ├── VAEDecoder (通用VAE解码)          │
│  └── VisionImageUtils (图像处理工具)    │
└─────────────────────────────────────────┘
                    ↑
┌─────────────────────────────────────────┐
│  独立组件（各自独立）                    │
│  ├── vision_generator (图像生成)       │
│  ├── video_generator (视频生成)        │
│  ├── vision_localizer (视觉定位)      │
│  └── vision_understander (视觉理解)   │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│  组合组件（拼接）                        │
│  └── vision_composed (把上面拼起来)   │
└─────────────────────────────────────────┘
```

### 第一步：VAE 下沉到共享层

**为什么？**
- VAE 编解码是通用功能
- 现在放在 video_generation_mixin 里，不合理
- 其他组件也可能要用 VAE

**做什么？**
1. 把 vae_encode/vae_decode 提取到 `src/common/L4_1_models/vision/shared/vae.py`
2. 做成独立的 `VAEComponent`，实现 TrainableComponent 接口
3. 注册到 module_registry

### 第二步：功能拆成独立组件

| 组件 | 功能 | 输入 | 输出 |
|------|------|------|------|
| vision_generator | 图像生成 | images | recon_images |
| vision_localizer | 深度估计 | images | depth_map |
| vision_understander | 概念识别 | images | concept_embedding |

### 第三步：组合组件

用 ComposedComponent 把上面这些组合起来，对外还是一个 vision 接口。

---

## 三、当前状态

| 指标 | 数值 |
|------|------|
| 活跃训练组件 | 32个 |
| 脑区覆盖 | 30/31 |
| vision 组件状态 | ❌ 已禁用（深度架构问题） |
| vision 单独测试 | ✅ 正常 |
| vision 系统测试 | ❌ 出错 |

---

## 四、一句话总结

**vision 组件太复杂了——7个 Mixin、2080行，一个组件干了所有视觉的事。VAE 是通用功能，应该下沉到共享层。视频生成、视觉定位、视觉理解应该拆成独立组件，再用组合组件拼起来。**
