# P857 GPU 识别链路修复 + XPU 训练路径判定——engine_router .gpus 缺失 / selected_backend 归一 / P610 安全核实 / P776 根因研究

> **专项类型**：检测线暴露 GPU 未识别 → 与 offload 对齐 → 逐层根因 → 修复验证 → P610 安全核实 → P776 根因研究收口
> **创建日期**：2026-10-21
> **作者**：AI 代理（完全访问模式）
> **生成模型**：豆包（Doubao）AI 代理
> **P 编号**：P857（实查 docs/validation P85x 段：P850-P856 已占用、P857 零命中；提交时 commit message 误标 [P852]（已占用——P852_长时间运行验证多源真实生效.md），本文档用 P857 修正，冲突登记见 §七）
> **前置专项**：P768（预测生成接回全脑）、P850（生产 boot 验证）、P851（收尾登记）、P853（batch 注入修复）
> **用户拍板**："和另一边对齐，再执行" → "根据建议执行"（收口 GPU 线：维持 CPU light、启动 P776 根因研究）

---

## 一、背景：检测线实证暴露 GPU 未进训练管线

训练持续检测线（双实例段 33668/33820 实测，thread_id=59050254345976834）发现：

- **boot 硬件扫描**：`selected_backend=cpu_torch、xpu_available=False、thread_limit=1、batch=1`——实际跑 CPU light 模式（d_model=64、每步 110-205 秒、首步 ~16.5 分钟编译预热）
- **Intel Arc 130T GPU（16GB）未进训练管线**——尽管 torch 2.14.1+xpu 已装、手动探测 `torch.xpu.is_available()=True`、`xpu tensor ok xpu:0 16.0`
- 语言组件 P825 修复双段生效（four_head 20.18→6.21 贴基线）、三环 step10 首次触发、多源线 gate_open=True 命中——**机制正确性已实证，性能瓶颈为 GPU 闲置**

## 二、与 offload 对齐（治理口径 + 风险警告）

offload 侧回传（o_000E4kizgQ6）：

- **P777/P792/P794 治理对象 = 系统内存 RAM 权重磁盘换出**（watermark=psutil RAM、换出 CPU 张量 int8 分片）——**与 GPU 是否识别零依赖**，GPU 修复不影响 offload 治理
- **P610 防护（main.py:101-108）是 P776 崩溃根因防线**：launcher 绕过 P610 后主进程真在 XPU 跑训练 → `mkl_tbb_thread.3.dll` 序数错误崩溃（0xc06d007f，两次同模式）——**启用 XPU 训练 = 重开崩溃风险**
- P792 显存拓扑仅认 torch.cuda（XPU→vram=0→UMA 档）——启用 XPU 需扩展 xpu 检测分支（offload 待命）
- **红线：触碰 P610 防护逻辑前必须同步 offload**（P776 根因域）

## 三、根因（2 处，逐层实证）

| 层 | 状态 | 证据 |
|----|------|------|
| 环境 | ✅ | torch 2.14.1+xpu、Arc 130T 实测可用、ipex 未装 |
| 扫描代码 | ✅ | 手动 scan_hardware：xpu_available=True、xpu_device_names=[Arc 130T] |
| **根因① engine_router L96** | ❌ | `info.gpus[0].name`——HardwareCapability 无 `gpus` 字段（真实字段=xpu_device_names/cuda_device_names）→ AttributeError 被 except 吞 → 硬件检测失败返回 None → 推理引擎注册回退 CPU。33820 boot 日志实证：`engine_router: 硬件检测失败: 'HardwareCapability' object has no attribute 'gpus'` |
| **根因② capabilities L220-221** | ❌ | scan_hardware 顺序 `_select_backend`（选 "xpu"）→ OSAL 覆盖无条件 `selected_backend="gpu"`（语义值非 torch 合法 device）→ `_apply_thread_limits` 的 is_gpu_backend("gpu"!="xpu"/"cuda") 判 False → CPU 线程逻辑 |

## 四、修复 + 验证（提交 c64f171）

- **修复①**：engine_router L96 → `(info.xpu_device_names or info.cuda_device_names or ["CPU"])[0]` 兼容真实字段
- **修复②**：capabilities L220-221 → 归一 `"xpu" if cap.xpu_available else "cuda"`（torch 合法 device 语义）

验证全绿：

| 项 | 结果 |
|----|------|
| py_compile | ✅ PASS（2 文件） |
| scan_hardware | ✅ selected_backend=xpu、max_workers=4、thread_limit=7（GPU 线程分支） |
| engine_router 复现 | ✅ backend=xpu gpu=Intel(R) Arc(TM) 130T GPU (16GB)——硬件检测恢复 |
| XPU 训练探针 | ✅ xpu 前向/反向/梯度 + latent_prior train_step（loss=1.3993 requires_grad=True） |
| 架构审查 | ✅ ERROR=2+WARNING=8 零新增（与基线一致） |
| 冒烟测试 | ✅ 674 passed（77.78s） |
| 导入健康 | ⚠️ 2 NameError 存量（snn/transformer trainer——非本次改动文件，未触碰） |

## 五、P610 安全核实（关键——修复未绕过防护）

P610 防护（main.py L99-109）：主进程（非 inference_xpu worker）**无条件 monkey-patch `torch.xpu.is_available=lambda: False` + `device_count=lambda: 0`**——SYCL/LevelZero 运行时永不进主进程。

**核实结论**：主进程里 xpu_available 恒 False（被 patch）→ capabilities L220 条件（xpu_available）不满足 → 不进入 OSAL 覆盖分支 → selected_backend 保持 `_select_backend` 的 cpu_torch——**P852 修复不改变主进程 backend，P610 防护完好**。修复实际生效面：engine_router .gpus 消除（主进程生效）；selected_backend 归一（worker/探针等非主进程路径正确性）。

## 六、P776 根因研究（本轮执行，修正方向）

**实证**：

| 环境 | xpu_available | 张量运算 | 崩溃 |
|------|--------------|---------|------|
| 主进程（P610 禁用） | False（补丁强制） | — | 无（防护生效） |
| **worker 子进程**（inference_xpu 模拟） | **True** | **xpu:0 正常** | **不崩** |
| 主进程绕过 P610（P776 事故） | True | — | **0xc06d007f 崩溃** |

环境事实：完整 Intel oneAPI 2026.1.0 工具链（mkl/intel-sycl-rt/onemkl-sycl-*/intel-opencl-rt）；`mkl_tbb_thread.3.dll` v2026.1.0 全盘仅一份（无版本冲突副本）。

**结论**：
1. 序数错误**只发生在主进程路径**（主进程绕过 P610 加载 XPU 运行时链 → oneDNN 初始化 → mkl_tbb_thread 2026.1.0 接口序数错配）
2. **worker 子进程（干净加载环境）xpu 完全可用且不崩**（device_count=1、tensor 运算正常）
3. **P610 = 正确设计**（主进程永不碰 XPU；XPU 走 worker）
4. **修正建议**：~~方向 1（解 dll 兼容）~~ = 死路（主进程本就不该跑 XPU）；**正确路径 = 方向 2：训练循环搬独立 worker 子进程**（复用 P610 worker 架构，规避 dll 问题）

## 七、编号冲突登记（commit message 误标 [P852]）

- commit c64f171 message 标 `[P852] GPU识别链路修复`——但 P852 已占用（`P852_长时间运行验证多源真实生效.md`，他线）
- 本文档用 **P857**（实查 P850-P856 占用、P857 零命中）修正
- commit 历史无法改写——本登记作废该误标（代码注释为 [P85x] 占位符未写死，无代码层撞号）

## 八、产物与边界

- 产物：提交 c64f171（engine_router.py + capabilities.py，8 insertions/2 deletions，pre-commit 全闸门 Passed）
- **训练上 GPU = 后续专项**：训练 worker 化（训练循环搬子进程 + IPC + 权重同步）——架构级改动，待主线机制验证稳定后立项（当前 CPU light 为 P610 防护下正确状态）
- 当前主线：33820 稳定运行（R0004/step17 完成，三环 step20/30 复测点待检测线续盯）
- 诚实边界：P852 修复下次重启生效（当前 33820 已加载修复前字节码）；主进程训练仍 CPU（P610 强制）——非 bug 是有意防护
