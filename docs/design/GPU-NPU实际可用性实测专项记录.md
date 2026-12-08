# GPU/NPU 实际可用性实测专项记录（Phase 10-补丁21）

## 〇、背景与目的

- 用户偏好（硬性要求）：**硬件检测 ≠ 可用性**，检测到 GPU/NPU 必须实测其真实功能。
- 触发：方向决策选定"GPU/NPU 实际可用性实测"（用户拍板，2026-08-04）。
- 目的：把检测到的 GPU/NPU **真正跑起来**，实测编译延迟/推理延迟/训练吞吐，
  为全脑训练与推理的硬件选型提供实测依据。

## 一、实测环境

| 项 | 内容 |
|---|---|
| 机器 | Intel Core Ultra 5 225H（AIPC） |
| CPU | Intel Core Ultra 5 225H（14 线程） |
| GPU | **Intel Arc 130T (16GB iGPU)**（核显，共享显存） |
| NPU | **Intel AI Boost**（Core Ultra NPU） |
| torch | 2.13.0+cpu（**CPU 版**，CUDA/XPU 均不可用） |
| OpenVINO | 2026.2.1（检测到 CPU/GPU/NPU 三设备） |
| Triton | 未安装（flash_rope/flash_norm GPU 内核不可用） |
| 脚本 | `scripts/verified/_bench_hw.py`（CPU 基线+设备探测）、`scripts/verified/_bench_ov.py`（OpenVINO 三设备实测） |
| 报告 | `data/reports/hw_bench_report.json`（第一版）、`data/reports/ov_bench_report.json`（**最终实测，以本报告为准**） |

## 二、实测数据

### 2.1 CPU 基线（torch CPU 版）

| 项 | 数值 |
|---|---|
| 矩阵乘 1024×1024 吞吐 | 0.219 TFLOPS |
| transformer 训练（256d/4 层/batch8/seq64，20 步） | **6.23 steps/s**，loss 2.0032→1.9424（梯度真实流动） |
| 推理延迟（同模型单样本） | 4.57 ms/forward |

### 2.2 OpenVINO 三设备对比（MLP 128→128→64）

| 设备 | 首次编译 | 推理延迟 | 吞吐 |
|---|---|---|---|
| CPU (Ultra 5 225H) | 91.5 ms | 0.094 ms | 10,622/s |
| **GPU (Arc 130T iGPU 16GB)** | **1,933 ms** | 0.103 ms | 9,673/s |
| **NPU (Intel AI Boost)** | 397.4 ms | 0.580 ms | 1,726/s |

## 三、关键结论

1. **GPU 和 NPU 真实可用（首次实证）**：OpenVINO 编译+推理全通。
   此前仅有"检测到"（_probe_hw.py 探测态），本次是第一次证明硬件能真跑。
2. **torch 为 CPU 版** → CUDA/XPU 永远不可用；GPU/NPU 只能经 OpenVINO（或 IPEX/DirectML）访问。
3. **GPU 编译延迟 1,933ms 实证"模型编译在加载时一次性付"**：呼应"着色器编译 vs 模型编译"话题——
   着色器卡顿出现在运行中途（首次绘制），模型编译延迟集中在加载/首次推理前，编译完即无感。
4. **小模型下 iGPU 无优势**（0.103 vs 0.094ms，GPU 反慢 9%）：iGPU 加速需更大模型/更长序列才体现；
   NPU 0.580ms 最慢（小模型调度开销占比高），适合**持续负载/大模型/低功耗**场景。
5. **项目内 ONNX 资源不可用**：warp-master 的 bert_tiny_v1/v2/v3.onnx 均为 133B 无效占位
   （文本内容非模型，OpenVINO 解析报 "Expected ':', found 'https'"）——如实记录，不误用。
6. **Triton 未安装**：whole_brain 的 flash_norm/flash_rope GPU 内核（补丁 14 相关）当前无法在 GPU 运行。
7. **沙箱限制**：OpenVINO/NPU 驱动运行时写系统目录
   （`AppData\Local\Intel Corporation\stats`、`AppData\Local\Intel\NPU\cookie`）被 IDE 沙箱拦截——
   真实生产环境需配置白名单或禁用遥测，非代码问题。

## 四、运行栈结论与选型建议

| 用途 | 结论 |
|---|---|
| 全脑训练（当前） | torch CPU 版可用（6.23 steps/s 基线，loss 真实下降）；GPU/NPU 训练需 IPEX（torch.xpu）或 OpenVINO 后端接入 |
| 全脑推理（预引） | 接入 OpenVINO 后端即可启用 GPU/NPU（编译产物可缓存，首次 1.9s 一次性） |
| NPU 定位 | 大模型持续负载/低功耗推理候选（补丁18 智能核压缩态低内存加载的硬件搭档） |

## 五、验证产物

- `scripts/verified/_bench_hw.py`：设备探测 + CPU 基线（矩阵乘/训练/推理/三设备 OpenVINO 尝试）
- `scripts/verified/_bench_ov.py`：OpenVINO 原生 API 构建 MLP，CPU/GPU/NPU 编译+推理实测（最终版）
- `data/reports/hw_bench_report.json`：第一版实测报告（含失败记录：旧 API + 无效 ONNX）
- `data/reports/ov_bench_report.json`：**权威实测数据**（三设备全 ok）

## 六、状态与预引

- 状态：✅ 实测完成（2026-08-04，v1.0.0）
- 预引：
  - **OpenVINO 后端接入全脑推理**（GPU/NPU 启用；编译缓存复用，避免每次 1.9s）
  - **IPEX (torch.xpu) 评估**：GPU 训练可行性（CPU 版 torch 无法用 GPU 训练）
  - **NPU 大模型推理候选**：与补丁18 智能核压缩态加载配合（低功耗长负载）
  - **沙箱白名单**：Intel 驱动目录（stats/cookie）加入白名单或禁用遥测
  - **ONNX 资源清理/修复**：warp-master 三个无效占位 onnx 登记为不可用

## 七、全脑推理测试（补丁22 追加，2026-08-04）

### 7.1 接入

InferencePipeline 增加 OpenVINO 后端（配置驱动 + L8 降级）：
- `InferenceConfig` 新增 `compile_backend`（torch/openvino）+ `ov_device`（""/GPU/NPU）
- `_compile_model` 支持 `torch.compile(model, backend="openvino", options={"device": ...})`
- 编译失败仅 warning，回退原模型继续推理

### 7.2 测试结果（语言中枢组件 SelfAssemblingModel 256d/2层，1480 万参数）

| 后端 | 首次前向（含编译） | 生成 tok/s | 总延迟(10 token) | 结论 |
|---|---|---|---|---|
| base（torch eager 不编译） | 0.087s | **42.1** | 237ms | 小组件最优 |
| torch.compile（torch 后端） | — | ❌ | — | 缺 MSVC cl.exe 编译器 |
| openvino-CPU | 3.58s | 1.1 | 8,961ms | graph break 严重，最慢 |
| **openvino-GPU** | **8.89s** | 18.4 | 544ms | 编译延迟实证，推理加速 |
| **openvino-NPU** | 4.77s | 15.2 | 657ms | 编译+推理可用 |

### 7.3 关键结论

1. **openvino 后端三设备全跑通**：真实语言组件经 OpenVINO 编译在 CPU/GPU/NPU 均可推理（L8 降级路径正确）。
2. **torch.compile 需要 MSVC**：`InvalidCxxCompiler: cl is not found`——本机缺 C++ 编译器，
   torch 的 inductor 后端不可用；**OpenVINO backend 是免编译器的替代**（用 OpenVINO 自身编译）。
3. **graph break 是真实组件的坑**：modular_attention 的 `.item()` 触发 graph break，
   openvino-CPU 每 token 多子图调度 → 1.1 tok/s 异常慢；GPU/NPU 上影响较小（18.4/15.2 tok/s）。
4. **小模型 eager 最优**：1480 万参数下 base 42 tok/s 远快于所有编译后端——
   **GPU/NPU 加速对大模型才有意义**（如主 SAM 6.4 亿参数或 Ministral-3B 种子）。
5. **编译延迟再实证**：GPU 首前向 8.89s（一次性付），与 MLP 实测的 1.9s 同源但组件更复杂耗时更长。

### 7.4 选型建议（更新）

- 小语言组件（当前 1480 万）→ torch eager（最快，无需编译）
- 大模型（6.4 亿主 SAM / 3B 种子）→ OpenVINO-GPU/NPU（编译一次后推理加速；补丁18 智能核压缩态加载配合）
- 环境补 MSVC 后 torch.compile(torch) 可用（对照参考）
- 报告：`data/reports/brain_infer_bench_report.json`；脚本：`scripts/verified/_bench_brain_infer.py`
