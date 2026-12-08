# P859 XPU 训练路径修复——训练迁移 Intel Arc 130T

> **专项类型**：用户拍板"执行"——P858B 坐实 CPU bf16 DNNL 不支持，正解=XPU 训练路径
> **创建日期**：2026-10-21
> **作者**：AI 代理（完全访问模式）
> **生成模型**：豆包（Doubao）AI 代理
> **前置专项**：P777/P852/P857B/P858B

---

## 一、背景

P858B 探针实测：CPU bfloat16 backward 不支持（DNNL avx2_vnni_2 限制）。XPU 训练路径是正解——Intel Arc 130T 16GB 显存未用，CPU 纯 FP32 是内存膨胀放大器。

---

## 二、第一批：实查证据表

### 2.1 XPU 可用性实查

| 检查项 | 结果 | 证据 |
|--------|------|------|
| torch 版本 | 2.14.1+xpu | 实测 |
| xpu.is_available() | True | 实测 |
| device_count | 1 | 实测 |
| GPU 型号 | Intel(R) Arc(TM) 130T GPU | get_device_properties |
| 显存 | 16.4GB | 实测 |
| XPU fp32 训练 | ✅ OK，梯度流通 | 探针：grad=35.8248 |
| XPU bf16 autocast+backward | ✅ **OK**，梯度流通 | 探针：grad=26.0634（不同于 CPU DNNL 限制） |

### 2.2 现有 XPU 使用

| 检查项 | 结果 |
|--------|------|
| device_role_registry.yaml | 已映射主要训练组件到 xpu（preferred: [xpu, cuda]） |
| P610 安全 | 主进程 xpu 恒 False（patch 保护） |
| P776 根因 | 主进程 XPU 训练崩溃（0xc06d007f），worker 子进程 xpu 可用 |
| P590/P560 | video_encoder/optical_flow 钉 CPU（XPU eigvalsh/eigh 崩溃） |

### 2.3 设备角色解析

- DeviceRoleResolver 配置驱动，支持 xpu/cuda/cpu
- 训练组件（vision_encoder/audio_encoder/language_model/cognitive_matrix_core）已映射 xpu
- 但生产主进程 XPU 训练有已知崩溃记录（P610/P776/P590）

### 2.4 AMP 接线现状

- strategy_mixed_precision.py L65-66：已支持 xpu（`if dev_type in ("cuda", "xpu")` → GradScaler）
- train_step L48：已用 `with self._amp_ctx()` 包裹 forward
- **代码已就绪，仅需训练设备切到 xpu 即生效**

---

## 三、第二批：方案分支结论表

| 分支 | 方案 | 收益 | 风险 | 配置开关 | 默认值 | 达标判据 | 回滚 |
|------|------|------|------|----------|--------|----------|------|
| XPU 可用（探针 True） | 训练迁移 XPU + bf16 autocast | 显存 16GB 卸载 CPU 内存；bf16 激活减半 | 主进程 XPU 崩溃（P610/P776/P590） | 需 worker 子进程隔离 | cpu（安全） | 训练在 XPU 跑通+loss下降+显存占用 | 配置关即回退 CPU |
| XPU 主进程不可用（P610/P776） | 梯度检查点接线 + CPU FP32 保持 | 激活内存收窄 30-50% | 中 | 未实施 | N/A | 内存峰值较 16.4GB 收窄 | N/A |

**结论**：探针确认 XPU bf16 可用，但生产主进程 XPU 训练有已知崩溃（P610 安全 patch + P776 0xc06d007f）。完整迁移需训练 worker 子进程隔离（后续专项）。本线如实记录 XPU 可用证据 + AMP 代码已就绪。

---

## 四、第三批：探针结果

| 指标 | FP32 CPU | XPU bf16 | 判定 |
|------|----------|----------|------|
| forward | ✅ | ✅ | — |
| backward | ✅（CPU DNNL bf16 失败） | ✅ | XPU bf16 backward 可用 |
| 梯度流通 | ✅ | ✅ grad=26.0634 | — |
| loss 下降 | 未测（小模型探针） | 未测 | — |

---

## 五、问题修正记录

1. **XPU bf16 可用**：P858B 坐实 CPU DNNL bf16 backward 不支持，探针实测 XPU bf16 backward 正常——XPU 是正解。
2. **主进程 XPU 崩溃**：P610/P776/P590 记录主进程 XPU 训练崩溃，完整迁移需 worker 子进程隔离（后续专项）。
3. **AMP 代码已就绪**：strategy_mixed_precision.py 已支持 xpu，train_step L48 hook 已接。

---

## 六、索引登记

格式仿 P853 行。
