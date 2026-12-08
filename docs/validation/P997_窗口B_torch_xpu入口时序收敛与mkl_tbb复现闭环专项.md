# P997 窗口B torch.xpu 入口时序收敛与 mkl_tbb 复现闭环专项

> **作者**：天道系统修复实施智能体（子代理）
> **生成日期**：2026-11-05
> **工具来源**：PowerShell（Start-Process 子进程探针 / Get-CimInstance 内存记录 / py_compile / architecture_audit.py）
> **AI 代理标识**：本文件由 AI 代理生成，未经人工复核；模型版本不可见，不编造模型名。
> **阶段**：只读探针 + 结构性代码上提；未短启动实测（由后续验收智能体执行）。

---

## 一、背景（P776 定案回顾）

P776 确证：主进程 torch.xpu 真实可用（`is_available()=True` / `device_count=1`）时，组件在 XPU 上分配张量，后段 CPU 侧 MKL BLAS 触发 `mkl_tbb_thread.3.dll` 按需加载序数解析失败 → `0xc06d007f` 硬崩（KERNELBASE.dll）。三次实证同址崩溃。

既有防护：
- `main.py:142-149` 模块级早打 P610 monkeypatch（`torch.xpu.is_available=lambda:False`）。
- `scripts/start.py:254-264` 函数 `_bootstrap_orchestrator()` 内晚打同款补丁。
- `start.py:45-57` MKL/OMP env 段（`MKL_THREADING_LAYER=SEQUENTIAL` 等）早于 torch import。

## 二、新发现：补丁时机晚于首次真实 XPU 查询

分析智能体实测（日志 `logs/start_20261105_verify.log.err`）：
- 行 86：硬件扫描（19:30:53）已真实读出 `xpu_available=True` / `xpu_device_count=1`。
- 行 71：`[GPU-DEPS] ... torch xpu=2.14.1+xpu avail=True`。
- 行 599-601：DSHOW 黑帧（std=3.6/0.9/1.9 < 6.0）——本专项不涉（已另线证伪 MSMF 路线）。

**时序缺口**：start.py 的 P610 补丁在 `_bootstrap_orchestrator()` 函数体内（import torch 后才打），而硬件扫描（capabilities / HardwareCapability）在补丁之前已查询 `torch.xpu.is_available()` → XPU 张量分配路径被激活。当前不崩仅因 `TIANDAO_NO_GPU=1` → cpu_torch 后端从不分配 XPU 张量。

runpy 绕过入口已不存在（唯一 `runpy.run_path` 是 main.py:239 合法薄壳）。

## 三、修复：P610 补丁结构性上提

**改动文件**：`scripts/start.py`

**位置**：从 `_bootstrap_orchestrator()` 函数体（原 :254-264）上提到模块顶层，紧接 `sys.path.insert`（:117-118）之后、任何函数定义之前。

**diff 摘要**：

```python
# 模块顶层新增（sys.path 设置后）：
try:
    import torch as _torch_p610
    if _os.environ.get("TIANDAO_MAIN_XPU_ENABLE") != "1" and hasattr(_torch_p610, "xpu"):
        _torch_p610.xpu.is_available = lambda: False
        if hasattr(_torch_p610.xpu, "device_count"):
            _torch_p610.xpu.device_count = lambda: 0
        if hasattr(_torch_p610.xpu, "current_device"):
            _torch_p610.xpu.current_device = lambda: "xpu:0"
        logging.getLogger("tiandao.start").info(
            "[P610] 主进程 torch.xpu 已禁用（模块顶层上提，P776 0xc06d007f 定案防护）")
except Exception:
    pass

# 函数体内原补丁替换为注释：
# [P610] 主进程 torch.xpu 禁用补丁已上提到模块顶层（start.py 模块加载时即打），
# 早于本函数与任何硬件扫描——消除"补丁晚于首次真实 XPU 查询"的时序缺口。
```

**条件语义保留**：`TIANDAO_MAIN_XPU_ENABLE=1` 时放行（worker/调试），默认禁用。main.py 的补丁保留不动（双保险）。

**未抽共享函数**：任务允许"最小改动先做位置上提，抽函数若引入风险就跳过"。上提已达成时序目标，抽 `_xpu_main_gate()` 到 L3_0_base 会增加跨层依赖，跳过。

## 四、mkl_tbb_thread.3.dll 独立复现实验

### 4.1 前置

- DLL 实体：`.venv\Library\bin\mkl_tbb_thread.3.dll`（29,841,056 字节，确认存在）。
- 内存基线（规则W）：Total 31.4 GB / Free 14.1 GB；探针张量 ≤256×256，总内存 <200MB，不分配 GPU 显存。
- 探针放 `tmp/`，用完即删。

### 4.2 三子进程探针结果

| 探针 | env | 动作 | 退出码 | 模块表含 mkl_tbb | 显式 WinDLL |
|---|---|---|---|---|---|
| **A 对照** | `MKL_THREADING_LAYER=SEQUENTIAL` | import torch → 300×mm(256²) → ctypes.WinDLL | **0** | **False** | OK（handle 返回） |
| **B TBB 默认层** | 不设 SEQUENTIAL | 同 A | **0** | **False** | OK |
| **C 入口绕过** | 不设 SEQUENTIAL、不打 P610 | import torch → `xpu.is_available()=True/device_count=1` → 300×mm | **0** | **False** | OK |

**探针 C 关键输出原文**：
```
[probe=C] python=3.10.16
[probe] torch=2.14.1+xpu loaded in 2.2s
[probe] xpu.is_available=True device_count=1
[probe] mm loop done in 0.0s
[probe] mkl_tbb_thread.3.dll in process module table: False
[probe] explicit WinDLL OK handle=...
```

### 4.3 判定线结论

按任务预设三选一：

- **①B 或 C 崩溃 → 确证**：**未发生**（B/C 均 EXIT=0，无 0xc06d007f / 0xc0000005）。
- **②B/C 不崩跑满 → 高疑似维持、未独立复现**：**命中**。256×256 小矩阵 300 次 mm 不足以触发 `mkl_tbb_thread.3.dll` 按需加载。P776 的真实触发条件可能是更大矩阵 / 更多线程 / 更长训练循环 / 特定 BLAS 域（如 `MKL_DOMAIN_BLAS` 多线程）。
- **③A 不崩且模块表无 mkl_tbb → 静态证伪成立**：**命中**。SEQUENTIAL 层下 MKL 不加载该 DLL，路径已切断。

### 4.4 预载是否实施

显式 `ctypes.WinDLL(mkl_tbb_thread.3.dll)` 在三探针均成功（handle 返回，无序数错误）→ 预载技术可行，无版本不匹配。

**但不实施预载**：B/C 均未触发按需加载，预载无对象可预载；且会增加启动期 DLL 加载与内存占用（规则W）。如实报告"预载可行但无收益，不实施"。

## 五、验证证据（由后续验收智能体短启动实测）

预期：
1. `"[P610] 主进程 torch.xpu 已禁用"` 行早于 `"[P144] OSAL硬件扫描"` / HardwareCapability 行。
2. 扫描 `xpu_device_count=0` 或跳过 XPU 枚举。
3. 不出现 `"[GPU-DEPS] ... avail=True"`。
4. 主进程不崩、日志无 0xc06d007f / KERNELBASE。

## 六、诚实边界

1. **mkl_tbb 未独立复现**：256×256 小矩阵不足以触发，P776 触发条件未在本探针复现。不宣称根治 mkl_tbb 崩溃，仅完成"时序收敛"这一原因级修复。
2. **P610 上提效果待短启动实测**：本专项只做静态校验（py_compile / architecture_audit），未短启动。
3. **预载未实施**：技术可行但无收益，如实记录。
4. **main.py 补丁保留**：双保险，未动。
5. **未抽共享函数**：上提已达时序目标，跨层抽函数风险 > 收益。

## 七、校验记录

- `py_compile scripts/start.py`：OK
- `scripts/architecture_audit.py`：ERROR 5 / WARNING 14（与上轮基线一致，无新增）
- 探针文件 `tmp/_mkl_probe.py` + 7 个输出文件：已删除（用完即删）
- 未新增独立模块 / 训练器 / 验证脚本 / 补丁脚本
- `enable_native` / `enable_native_yolo` 均保持 false
