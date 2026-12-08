# P921 XPU 启用三选一决策（风险前置 smoke + 保持 CPU 登记）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-30
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 性质：tmp smoke 探针 + 决策登记；**生产保持 CPU 零启用**；不回退 P915 A/B/C、P918/P919、P916 规则 Y、P917、SIOF、P914、unified_latent 0.945。
> 关联：P486（MKL TBB 0xc06d007f 修复）、P608/P610（崩溃定位 + XPU worker 隔离）。

## 编号确认

- `allocate_p_number.py --next` → **921**；P920=空间音频（他线）已占，P910-P919 已用。P921 可用。

## 一、风险前置检查

- torch 版本：**2.14.1+xpu**；`torch.xpu.is_available()=True`；设备 Intel Arc 130T GPU 16GB。
- P876 / 0xc06d007f 历史根因（实查 P486/P608/P610 文档）：
  - `mkl_tbb_thread.3.dll` 序数错误 = **MKL 按需加载 TBB 线程层失败**，历史触发于**主进程并发加载 SYCL + MKL + 其他原生库（cv2/ultralytics/whisper 等）的线程风暴**。
  - 既有修复：`start.py` 设 `MKL_THREADING_LAYER=SEQUENTIAL`（禁用 TBB 线程层，mkl_tbb_thread 不加载）。
  - P610 防线：**SYCL/XPU 挡在主进程外**，XPU 推理/训练走 worker 子进程（xpu_training_worker.py / xpu_inference_worker.py）；P608 崩溃定位表坐实主进程并发首载原生即崩。

## 二、最小 XPU smoke（独立子进程，不连累主链路）

探针 `tmp/p920_xpu_smoke.py`（Linear 64→32，fwd+bwd，与 CPU 参考 allclose）：

| 判据 | 阈值 | 实测 | 判定 |
|---|---|---|---|
| XPU fwd vs CPU allclose | atol<1e-5 | max diff **3.58e-7**，allclose=True | ✅ |
| XPU bwd grad vs CPU allclose | atol<1e-5 | grad allclose=True | ✅ |
| 不触发 0xc06d007f | 进程存活 | smoke=OK，子进程正常退出 | ✅（孤立子进程内） |
| WS | <20.43 GiB | peak **0.97 GiB** | ✅ |

**诚实边界**：smoke 是**干净孤立子进程**（无 Flask/cv2/MKL 线程风暴/并发原生加载）。它证明 XPU 计算本身数值正确、不崩，但**不等于主进程在全系统并发负载下安全**——历史崩溃触发面正是主进程并发原生加载，本 smoke 未复现该并发场景。

## 三、三候选决策

| 候选 | 评估 | 决策 |
|---|---|---|
| ①主进程放开 TIANDAO_MAIN_XPU_ENABLE=1 | **重开 P610/P608 主进程 SYCL 崩溃面**；smoke 只证孤立子进程干净，未证主进程并发负载稳定 | ❌ 不选（违反既有隔离防线） |
| ②XPU worker 子进程（复用 xpu_training/inference_worker.py） | 即 P610 既有隔离设计；smoke 等价于此形态；最低风险的真正用 XPU 路径 | 🟡 **登记为后续推荐路径（registered/disabled）** |
| ③保持 CPU | 当前全部训练/推理基线（1.73/7.55GiB）均 CPU 实测；零风险 | ✅ **本线采用** |

**结论：当前保持 CPU（③）。** XPU 数值能力已 smoke 验证（allclose 通过），但：
- 主进程 XPU（①）直接违背 P610 隔离，不启用；
- worker 子进程 XPU（②）是正确方向，但**生产全脑长窗 XPU 回归未跑**（本线不擅自接生产 worker）；
- 故本线登记"XPU 可用但保持 CPU"，worker 子进程路径列为后续 registered 候选项，待用户拍板后再做生产长窗 XPU 回归。

## 四、可回滚

- 生产未改任何 XPU 开关（保持 TIANDAO_NO_GPU=1 / CPU 默认）；无配置落盘启用项。
- 后续若选 ②，回滚=worker 子进程退出，主进程 CPU 不受影响。

## 五、遗留

- XPU worker 子进程生产全脑长窗回归（allclose + 无崩溃 + WS）待用户拍板启动。
- 主进程并发负载下 SYCL 稳定性未实测（本线故意不复现崩溃面）。
- 不启动：P915 Phase D 生产启用、空间音频三候选（P920 他线）、XPU 主进程放开。
