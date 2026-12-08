# P792 offload 跨硬件自适应联动专项

> 溯源署名（规则 U）：作者=豆包 Doubao·组织器子智能体 o_000E4kizgQ6；创建日期=2026-10-18。
> 前置：P777 已闭环（本机 Arc 130T 核显 UMA + NVMe 特调：watermark 8.0 硬值、无硬件检测）。
> 目标：把 P777 从"本机特调"升级为"硬件自适应通用机制"——dGPU / HDD / 低内存机自动适配。

---

## 一、硬件探测方法（_detect_offload_tier）

启动一次（调度器懒构造时），轻量：
- **存储档**：tmp/ 下 8MB 小文件读写计时（后即删，不磨损盘）→ IO MB/s；<150MB/s=HDD；
- **显存档**：torch.cuda.is_available() + VRAM；≥4GB=dGPU（兼容 XPU 被 P610 禁用=UMA）；
- **内存档**：psutil.virtual_memory().total；<16GB=低内存。

判定优先级：low_memory > dGPU > hdd > 默认 uma_nvme。

## 二、四档参数表（configs/systems/offload_scheduler.yaml hardware_tiers）

| 档 | watermark_gb | max_chunk_mb | quantize | max_swap_out_per_tick | 场景 |
|---|---|---|---|---|---|
| uma_nvme（本机） | 8.0 | 256 | true | 1 | Arc UMA + NVMe（与 P777 基线一致=零回归） |
| dgpu | 6.0 | 512 | false | 1 | 独立 VRAM≥4GB，磁盘兜底保守 |
| hdd | 4.0 | 128 | true | 1 | IO<150MB/s，避免频繁落盘拖垮 |
| low_memory | 1.5 | 128 | true | 2 | 总内存<16GB，激进换出 |
| tier_default（兜底） | 2.5 | 256 | true | 1 | 档未命中时 |

**显式优先**：yaml 顶层显式字段（watermark_gb=8.0 等）覆盖档默认；档仅作"未显式配置时"默认。

## 三、实施记录（2026-10-18）

| 文件 | 改动 |
|---|---|
| `src/common/L4_0_engines/system/offload_scheduler.py` | 加模块级 `_detect_offload_tier()`；构造时合并档参数（显式>档默认） |
| `configs/systems/offload_scheduler.yaml` | 加 `hardware_tiers:` 四档+tier_default |

零改动：P777 钩子/水位联动逻辑、HTTP 路由、训练热路径。

## 四、验证结果

- py_compile：exit=0；
- 本机实测（tmp/offload_tier_sim.py，**8 PASS / 0 FAIL**）：
  - facts={ram:31.4GB, vram:0, io:1954MB/s} → **uma_nvme**；
  - watermark_gb=8.0 / max_chunk_mb=256 = 与 P777 基线一致（零回归）；
  - 档选择优先级：low_memory/dgpu/hdd/uma_nvme 模拟注入全 PASS。
- 架构审查：ERROR 2 / WARNING 7（与基线一致，零新增）。

## 五、遗留

- dGPU 档 quantize=false 路径未经真机验证（本机无 CUDA dGPU）；
- HDD 阈值（150MB/s）为经验值，待真机校准；
- 档参数在调度器下次懒构造时生效（运行进程无需重启）。
