# P598 推理模型 XPU 归位专项（XPU 检测误判 → 模型迁移被跳过）

> **状态**：已完成
> **侧别**：混合侧
> **类型**：任务记录

> 背景链：P594（防批量实例化，装配期内存 -90%）→ P595（活性归位矩阵）→ 本专项（2026-10-11 真机：推理模型名义 device=xpu 实际权重全留 CPU，GPU 利用率≈0、CPU 100%）
> 复现：`tests/` 无独立用例（真机验证闭环，见"四、验证结果"）；修改点均有 py_compile + ruff 检查
> 数据产物：`logs/tiandao.log`（PID 17392 本次运行）、本机 GPU 性能计数器

## 一、问题背景（用户诉求）

用户观察：**"为什么模型文件也放到 CPU 里面跑，它不应该在 GPU 上吗？GPU 只是训练有问题，推理没有问题。"**

真机实测（2026-10-11 修复前）：
- GPU 3D 引擎利用率仅 **4-7%**（Intel Arc 130T 16GB，驱动 32.0.101.9033）
- CPU 占用 **100%**（gpu_cohort_scheduler 日志反复 `CPU占用=100.0%`）
- GPU 显存占用 **0 MB**
- 系统日志自相矛盾：`主干=SelfAssemblingModel, 设备=xpu`（标签）但计算全在 CPU

## 二、根因链（三层误判，全部可复核）

| # | 环节 | 代码 | 误判机制 |
|---|------|------|----------|
| 1 | OSAL 设备语义 | `_probe_osal()` 返回 `osal_primary_device="gpu"` | OSAL 层把 Intel Arc 报告为通用语义 **"gpu"**（非 torch 的 "xpu"） |
| 2 | 后端选择保留原串 | `scan_hardware()` L216-218 | `osal_primary_device=="gpu"` 且 GPU 可用 → `selected_backend = "gpu"`（**保留 OSAL 原始字符串**） |
| 3 | 迁移判断只认字面值 | `apply_to_torch()` `is_gpu` 判定 | **只认 `"cuda"` / `"xpu"` 字面值**——`"gpu"` 不匹配任一 → `is_gpu=False` → 跳过 torch device 迁移 → **模型权重永远留在 CPU** |

直接证据（修复前日志）：`brain_soul: [硬件] 扫描完成 backend=gpu, torch迁移 applied=False model_moved=False (selected_backend=gpu，非 GPU，跳过 torch 迁移)`

**并行问题**（同类 cuda-only 检测）：
- `DeploymentTierSelector._detect_gpu()`（tier.py:402）：只 `torch.cuda.is_available()` + nvidia-smi → Arc XPU 判 `gpu=N` → 部署档位按无 GPU
- `LaptopOptimizer._detect_gpu()`（laptop.py:44）：只 `torch.cuda.is_available()` → `gpu=False` → **主模型被 INT8 量化 + CPU 推理优化**（bootstrap.py:230 对主模型执行）

**对照组（能力层正确识别）**：`capabilities.py` `xpu_available = torch.xpu.is_available()` 正确识别 XPU；训练桥接 `unified_training_bridge` 自行探测 XPU → 训练设备 xpu 生效。**训练/推理两套检测并存，推理侧被误判拖回 CPU。**

## 三、修复内容（3 处，全部可回滚）

| 文件 | 修改 | 语义 |
|------|------|------|
| `src/common/L3_0_base/hardware/capabilities.py` `apply_to_torch()` | `device_str=="gpu"` 时归一化为 `xpu`（xpu 可用）或 `cuda`（cuda 可用）；`is_gpu` 按归一后值判定 | 核心修复：OSAL 通用语义 "gpu" → torch 具体后端，模型真正 `.to('xpu')` |
| `src/common/L2_0_tools/optimizer/laptop.py` `_detect_gpu()` | `cuda OR xpu` 任一可用即 True | 修复主模型被 INT8 量化到 CPU（XPU 推理无崩溃史，崩溃仅训练上下文） |
| `src/common/L4_0_engines/infra/deployment/tier.py` `_detect_gpu()` | 同上 | 部署档位正确识别 Arc → 全局设备策略按 GPU |

导入链路（真实现唯一权威）：`brain_soul.py → L4_0_engines/hardware/capabilities.py（壳）→ L3_0_base/capabilities.py（薄壳）→ L3_0_base/hardware/capabilities.py（真实现，已改）`

## 四、验证结果（2026-10-11 真机，PID 17392）

| 指标 | 修复前 | 修复后 | 证据 |
|------|--------|--------|------|
| torch 迁移 | `applied=False model_moved=False` | **`applied=True model_moved=True`** | 日志 `brain_soul: torch 默认 device 已切到 xpu (cards=1)` |
| 部署档位 GPU | `gpu=N` | **`gpu=Y`** | 日志 `DeploymentTierSelector: 硬件检测: gpu=Y` |
| 主干模型设备 | xpu（标签） | xpu（真实迁移） | `tiandao.trunk: 设备=xpu` + model_moved=True |
| 训练桥接 | xpu | xpu（保持） | `unified_training_bridge: 训练设备已设为 xpu` |
| CPU 占用 | **100%** | **18%** | `Win32_PerfFormattedData_PerfOS_Processor` 实测 |
| GPU 3D 引擎 | 4-7% | **2-16%（活动）** | `\GPU Engine(*)\Utilization Percentage` 实测 |
| 崩溃 | — | **无**（无 0xc06d007f/CRITICAL/Traceback） | 日志全量检索 |

系统完整运行：GGUF 注入成功（DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M，233373696 参数，27.1s）、循环权重注入绑定（P421）、训练步 0 loss=17574、Phase8 视频感知已启动、Flask :7860 路由 201。

**独立复现验证**（修复逻辑）：
- `LaptopOptimizer()._use_gpu = True`（修复前 False）
- `DeploymentTierSelector()._detect_gpu() = True`（修复前 False）
- `torch` 独立验证：`model.to('xpu')` 成功，参数设备 `xpu:0`，matmul 2048×2048 0.375s

## 五、诚实边界（如实声明）

1. **Windows 显存计数器显示 0 MB** 与 `model_moved=True` + GPU 3D 引擎活动矛盾——Intel Arc 在 Windows 的 `GPU Process Memory Dedicated Usage` 计数器对驱动 32.0.101.9033 读数不可靠（已知 Arc 驱动问题），以 `model_moved=True` + GPU 引擎活动为计算在 GPU 执行的证据。
2. **训练已走 XPU**（桥接就绪、实测无崩）。用户观点"训练有问题"指历史 0xc06d007f 崩溃（P510 曾降级钉 training）；当前 P502-v7 已解封。若需训练强制留 CPU，改 `configs/systems/adaptive_device.yaml` 的 `cpu_ops` 追加 `training` 即热熔断（无需改代码）——本次未动训练策略。
3. **XPU 推理崩溃风险**：历史 0xc06d007f 崩溃在训练上下文；本次推理迁移实测无崩。若后续 XPU 推理触发硬崩，回滚方式见下。
4. 本次 3 文件改动均在工作区，未提交 git（与 P593/P594/P565 一致，统一待提交）。

## 六、回滚方式

```powershell
# 三处修改均为局部逻辑，反向 Edit 即可；或 git 恢复（改动未提交）
git checkout -- src/common/L3_0_base/hardware/capabilities.py src/common/L2_0_tools/optimizer/laptop.py src/common/L4_0_engines/infra/deployment/tier.py
# 热熔断备选：configs/systems/adaptive_device.yaml cpu_ops 追加 "inference"（运行时生效，重启装配后强制 CPU 推理）
```
