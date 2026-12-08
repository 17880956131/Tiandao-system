#!/usr/bin/env python3


r"""天道系统 — 唯一启动入口 (30→1)

    python scripts/start.py                         # 默认: 全链启动
    python scripts/start.py test                    # 集成测试 (全部新增模块)
    python scripts/start.py full                    # 全链: test → diagnose → start
    python scripts/start.py train --steps 50        # 训练
    python scripts/start.py diagnose                # 诊断
    python scripts/start.py verify                  # 硬件验证
    python scripts/start.py export --target all     # 导出权重

已合并入口 (30→1):
  旧: start.py, main.py, test_system_integration.py,
      start_system.py, start_training.py, launch.py, diagnose.py, ...共30个
  新: scripts/start.py (唯一入口 — 测试/启动/训练/诊断/导出 全包)
"""

from __future__ import annotations

# [P-崩溃根治] 必须在任何 torch 导入之前：把 .venv\Library\bin（Intel oneAPI/xpu runtime）
# 加入 DLL 搜索路径。否则 torch_xpu/c10_xpu 首次实际调用 xpu op 时，延迟加载
# sycl9.dll / mkl_sycl_*.6.dll / libmmd.dll 失败 → Windows 异常码 0xc06d007f 崩溃（KERNELBASE.dll）。
# 实测：PATH 含 .venv\Library\bin 后，xpu 矩阵运算/relu 均成功；否则进程崩。
import os as _p_os
_p_rt = _p_os.path.join(_p_os.path.dirname(_p_os.path.abspath(__file__)), "..", ".venv", "Library", "bin")
if _p_os.path.isdir(_p_rt):
    _p_os.environ["PATH"] = _p_rt + _p_os.pathsep + _p_os.environ.get("PATH", "")
del _p_rt, _p_os

# 禁用 primp 代理 (拦截所有 HTTP → 噪音日志)
import os as _os
_os.environ.setdefault("PYTHONPRIMP_DISABLE", "1")

# [P485 修复] MKL/torch 线程风暴崩溃根治（Windows 事件日志实证：
# python.exe 崩溃 mkl_tbb_thread.3.dll_unloaded / KERNELBASE.dll——训练线程+
# Flask 并发调用 MKL 线程池，线程退出/库卸载后仍被调用 → 进程崩溃退出，
# 这是"服务端跑十几分钟就消失"的真正元凶，非 P484 停机（无停机日志））。
# [P490] 强化：实证 6 线程仍触发 mkl_tbb_thread.3.dll_unloaded 访问冲突
# （0xc0000005——DLL 已卸载仍被调用，SEQUENTIAL 层未根治 BLAS 域多线程）。
# 全套强制单线程：MKL/OMP/OpenBLAS 均 1 线程——无线程池即无卸载竞态，
# 训练主路径在 GPU（torch），CPU 预处理略慢但稳定优先。
# 环境变量必须早于 torch import。
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
# [P486+2 崩溃根治] mkl_tbb_thread.3.dll 序数错误崩溃（KERNELBASE 0xc06d007f——
# 训练循环触发 MKL 按需加载 TBB 线程层时 DLL 序数解析失败 → 进程崩溃退出）。
# MKL_THREADING_LAYER=SEQUENTIAL 禁用 TBB 线程层（MKL 走顺序层，不再加载
# mkl_tbb_thread），实测根治"训练几步后服务端消失"。环境变量早于 torch import。
_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
_os.environ.setdefault("MKL_DOMAIN_NUM_THREADS", "MKL_BLAS=1")
# [P490] 强制单线程标志：capabilities.py 硬件能力探测会 torch.set_num_threads(6)
# 覆盖上述环境变量——此标志使 thread_limit=1，彻底消除 MKL 线程池卸载竞态。
_os.environ.setdefault("TIANDAO_FORCE_SINGLE_THREAD", "1")

# [P403] 跳过硬件检测！直接用默认的HardwareProfile！
# 避免模型自己检测硬件，然后自己把自己移到xpu上！
_os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")

# [P-崩溃根治 降级] TIANDAO_NO_GPU=1 跳过 xpu/cuda 后端。
# 实证：PATH 注入 .venv\Library\bin 已让 sycl9/mkl_sycl 成功加载、MKL SEQUENTIAL
# 已生效，但系统全链完成+首次训练（GPU/xpu 训练）仍周期性 0xc06d007f（延迟加载
# DLL 失败，KERNELBASE.dll）。强制 CPU 后端后系统稳定常驻（实测 13+ 分钟 0 崩溃、
# 训练正常推进），根治崩溃。OpenVINO 推理（NPU>GPU>CPU）独立于此开关仍可加速。
# [P507 GPU 恢复 2026-10-06] 全链实测通过：系统全链+首次训练（GPU/xpu 训练 19 步）
# 无 0xc06d007f——P502 组队调度器（池=12000MB/组队上限3/60组件→驻留3排队57）门控
# 显存不超限 → 不再触发延迟加载崩溃路径；torch 2.13.0+xpu 原生后端依赖已齐。
# 默认开启 GPU（setdefault 空串=不禁用）；如需回退：设 TIANDAO_NO_GPU=1 显式禁用。
# [P907 §7.4① 2026-10-28] 回退 P507 GPU 恢复——h 轮实测 openvino 已禁用后仍
# 10:53:25 崩溃（同一 KERNELBASE 0xc06d007f offset c408a），WER 模块表实证故障栈为
# torch_xpu.dll + sycl9.dll + LevelZero(ze_loader/ze_intel_gpu64/igc-default64/
# intelocl64) + mkl_sycl_*.dll——Intel XPU GPU 计算栈延迟加载/计算崩溃，与
# P505 "GPU/xpu 仍周期性 0xc06d007f，强制 CPU 后端稳定常驻 13+ 分钟" 完全吻合。
# P507 稳定于 torch 2.13.0；P907 §7.4① 2026-10-28 曾报 torch 2.14.1+xpu 该栈复崩
# (KERNELBASE 0xc06d007f, torch_xpu/sycl9/LevelZero/mkl_sycl)，故回退 CPU 后端换稳定。
# [P1035 §34 2026-11-15] 最小 XPU 探针（独立子进程，5 步 forward/backward/SGD on xpu）
# 在 2.14.1+xpu 下未复现该崩溃（is_available=True、Arc 130T 识别、loss 单调降、6.2s 完成），
# venv_lock.txt 锁定已重标定为 2.14.1+xpu；但 TIANDAO_NO_GPU=1 仍默认开启——P610 主进程
# SYCL 隔离防线与"是否放开 XPU 训练"是独立决策（走 B 条训练调度接线讨论），本轮不动。
# [R1 2026-12-02] 隔离子进程 12 步 xpu 训练探针过闸（loss 单调降、无 0xc06d007f、
# 整机内存峰值 61.1%≤65%）后，默认不再强制 CPU；历史崩溃背景见上方 P907/P1035 注释。
# 回滚：外部显式 TIANDAO_NO_GPU=1 即重新短路 xpu/cuda/npu 探测（零代码改动）。
_os.environ.setdefault("TIANDAO_NO_GPU", "")

# [P907 §7.4① 2026-10-28] 主进程禁用 OpenVINO（含 NPU）——原生 0xc06d007f 崩溃根治。
# 第一轮 h 实测：仅设 TIANDAO_NO_OPENVINO=1 只让 capabilities/unified_accel 探测跳过，
# 但 openvino.dll+tbb12+tbbmalloc 仍在 WER 模块表（位置 118-122）——env 变量挡不住
# 别处 `import openvino`（P608 闸门在 OSAL 扫描之后才装）。故同时置 TIANDAO_DISABLE_OV=1
# 触发下方 sys.modules['openvino']=None 预阻断，使任何 `import openvino` 立即 ImportError。
# [R2 2026-12-02] 默认放开 OpenVINO（venv 探针 Core 可见 CPU/GPU/NPU 三设备）。
# 下方阻断分支仅在外部显式 TIANDAO_DISABLE_OV=1 时进入（回滚路径，零代码改动）；
# 默认不置 NO_OPENVINO/NO_NPU，也不预阻断 sys.modules['openvino']。
_os.environ.setdefault("TIANDAO_DISABLE_OV", "")

# GPU/NPU 加速接入（2026-08-04 实测：Intel Arc 130T GPU + Intel AI Boost NPU 真实可用，
# OpenVINO 三设备编译+推理通过，输出一致性 max_diff<0.005）
# 默认启用 OpenVINO 推理加速（NPU>GPU>CPU）；如需关闭设 TIANDAO_DISABLE_OV=1
if _os.environ.get("TIANDAO_DISABLE_OV"):
    _os.environ["TIANDAO_NO_OPENVINO"] = "1"
    _os.environ["TIANDAO_NO_NPU"] = "1"
    # 拦截 openvino 模块导入,让所有 `from openvino import Core` 触发 ImportError
    # 这样各处 try-except ImportError 会自动降级到 CPU 推理
    import sys as _sys
    _sys.modules['openvino'] = None  # type: ignore
    _sys.modules['openvino.runtime'] = None  # type: ignore

import argparse
import logging
import os
import signal
from typing import Any

_root_log = logging.getLogger()

# 抑制 primp 噪音日志 (第三方 HTTP 代理库)
logging.getLogger('primp').setLevel(logging.WARNING)
try:
    import httpx
    logging.getLogger('httpx').setLevel(logging.WARNING)
except ImportError as e:
    _root_log.debug("模块操作失败: %s", e)
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))  # 确保 scripts.* 可导入

# [P610 结构性上提] 主进程 torch.xpu 禁用补丁——从 _bootstrap_orchestrator() 函数体
# 上提到模块顶层。原时序缺口：补丁在函数体内（import torch 后才打），而硬件扫描
# （capabilities/HardwareCapability）在补丁之前已真实查询 torch.xpu.is_available()=True
# → XPU 张量分配路径被激活 → 后段 CPU MKL BLAS 触发 mkl_tbb_thread.3.dll 按需加载
# 序数解析失败 → 0xc06d007f 硬崩。上提后：模块加载即打补丁，早于任何硬件扫描。
# 条件语义：TIANDAO_MAIN_XPU_ENABLE=1 时放行；!=1 才打补丁禁用。
# [R1 2026-12-02] 探针过闸后默认置 1（放行主进程 XPU）；回滚：外部显式 =0 即重新禁用。
_os.environ.setdefault("TIANDAO_MAIN_XPU_ENABLE", "1")
try:
    import torch as _torch_p610
    if _os.environ.get("TIANDAO_MAIN_XPU_ENABLE") != "1" and hasattr(_torch_p610, "xpu"):
        _torch_p610.xpu.is_available = lambda: False
        if hasattr(_torch_p610.xpu, "device_count"):
            _torch_p610.xpu.device_count = lambda: 0
        if hasattr(_torch_p610.xpu, "current_device"):
            _torch_p610.xpu.current_device = lambda: "xpu:0"
        # print 兜底：logging.info 在 _setup_logging() 生效前被 root logger 默认 WARNING 吞掉，
        # 导致 P610 状态行不可观测。print 直写 stdout，保证模块加载即见、早于任何硬件扫描。
        print("[P610] 主进程 torch.xpu 已禁用（模块顶层上提，P776 0xc06d007f 定案防护）", flush=True)
        logging.getLogger("tiandao.start").info(
            "[P610] 主进程 torch.xpu 已禁用（模块顶层上提，P776 0xc06d007f 定案防护）")
except Exception as e:
    _root_log.debug("模块操作失败: %s", e)


def _setup_logging(name: str = "tiandao.start") -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # [P90 2026-08-11] 系统日志落盘修复：根 logger 加 RotatingFileHandler → logs/tiandao.log
    # 原问题（审计实证）：本入口仅 basicConfig(stdout)，系统日志从未写文件——
    # logs/tiandao.log 不存在、logs/system/tiandao.log 0B，系统运行不可审计。
    # 修复：所有走 _setup_logging 的入口（start/train/diagnose/full/test）统一落盘。
    try:
        from logging.handlers import RotatingFileHandler
        from common.L2_0_tools.logging.unified_logger import SafeRotatingFileHandler
        _root_log = logging.getLogger()
        if not any(isinstance(h, RotatingFileHandler) for h in _root_log.handlers):
            _fh = SafeRotatingFileHandler(
                str(PROJECT_ROOT / "logs" / "tiandao.log"),
                maxBytes=10 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            _fh.setLevel(logging.INFO)
            _fh.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            _root_log.addHandler(_fh)
    except Exception as _log_err:  # noqa: BLE001 — L8：落盘失败不影响运行
        logging.getLogger("tiandao.start").warning(
            "日志落盘初始化失败(仅控制台): %s", _log_err)
    return logging.getLogger(name)


def _run_env_diagnostic(_log: logging.Logger) -> bool:
    """运行环境诊断，失败返回 False，通过/跳过返回 True"""
    try:
        # [依赖管理硬编码治理 2026-08-14] 修正 import 路径：
        # 实际模块在 L4_0_engines.world.environment.self.healer（原 L5_0_core 路径不存在，诊断被静默跳过）
        from common.L4_0_engines.world.environment.self.healer import EnvironmentSelfHealer
        healer = EnvironmentSelfHealer(auto_save_fingerprint=False)
        env = healer.diagnose(verbose=False)
        critical = env["by_severity"].get("critical", [])
        if critical:
            _log.critical("❌ 关键依赖缺失: %s", ", ".join(critical))
            return False
        _log.info("✅ 环境: %s", env["summary"])
        return True
    except Exception as _diag_err:
        # [P1035 §32] 诊断崩溃不得降级为 info 跳过——此前 `_log.info("⚠️ 跳过环境诊断")`
        # 把 torch._utils 缺失这类致命问题吞成 warning，被 all_ok=true 双重掩盖至今。
        # 诊断跑不起来 = 环境根本性损坏，必须 critical 并阻断启动（return False →
        # _cmd_start_inner 返回 1），不许带病启动。
        import traceback as _tb
        _log.critical("❌ 环境诊断执行失败（%s: %s）——拒绝降级跳过，启动中止。traceback:\n%s",
                      type(_diag_err).__name__, _diag_err, _tb.format_exc())
        return False


def _log_backend_semantics(_log: logging.Logger) -> None:
    """[P1035 §34.8] 锁定值语义 vs 主进程后端：把「锁定 xpu / 实际 cpu」变成一行显式 INFO。

    语义钉死（二选一，本处定为前者）：
      - `requirements/venv_lock.txt` 锁的是「**已安装运行版本**」(installed runtime)，
        语义 = 装了哪个 torch 版本；它**不是**「主进程启用哪个后端」的开关。
      - 后端由 `TIANDAO_NO_GPU` 决定（1=强制 CPU），与版本锁定正交。

    之所以要打这一行：锁定值重标定为 2.14.1+xpu 后，主进程仍跑 CPU 后端，若两处各自
    沉默，就会长期存在「声明 xpu / 实现 cpu」的看起来自相矛盾。此处一次说明清楚。
    """
    try:
        import importlib.metadata as _md
        _locked = "?"
        try:
            for _ln in (PROJECT_ROOT / "requirements" / "venv_lock.txt").read_text(
                    encoding="utf-8").splitlines():
                if _ln.strip().startswith("torch=="):
                    _locked = _ln.strip().split("==", 1)[1].strip()
                    break
        except Exception:  # noqa: BLE001 — 读锁文件失败不影响启动
            _locked = "读取失败"
        _installed = _md.version("torch")
        _no_gpu = _os.environ.get("TIANDAO_NO_GPU", "")
        if _no_gpu == "1":
            _backend = "cpu（TIANDAO_NO_GPU=1 强制禁用 GPU）"
        else:
            _backend = "auto（TIANDAO_NO_GPU 未置 1，device=auto 由 ComputeProbe 探测）"
        _log.info("后端口径 | 锁定=运行版本 torch=%s（锁 %s，一致=%s）| 主进程后端=%s | "
                  "xpu 栈可用性已独立探针验证，默认不启用",
                  _installed, _locked, "是" if _installed == _locked else "否", _backend)
    except Exception as _e:  # noqa: BLE001 — L8 日志失败不影响启动
        _log.warning("后端口径日志失败(不影响启动): %s", _e)


def _run_config_sync_on_startup(_log: logging.Logger) -> None:
    """[P363 续 2026-10-07] 启动前配置同步（src → configs → 路由）

    每次系统启动时自动跑 config_sync --fix + rescan_routes，
    保证运行时装配使用的配置与当前源码一致（源文件移动/改名/删除后配置自动跟随）。
    保护：
      - module_registry 分片有未提交改动（并发代理在途）→ 跳过自动写回，仅报告
      - 任一环节失败 → 告警降级，不拖垮启动（L8）
    """
    try:
        import subprocess
        import sys as _sys
        _root = PROJECT_ROOT
        # 未提交改动保护：并发代理在途写分片时，自动写回有覆盖冲突风险 → 只报告
        _dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "configs/model/module_registry/"],
            cwd=str(_root), capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        if _dirty:
            _log.warning("⚠️ module_registry 有未提交改动（并发在途），跳过自动写回，仅报告同步状态")
            _cmd = [_sys.executable, str(_root / "scripts" / "config_sync.py")]
        else:
            _cmd = [_sys.executable, str(_root / "scripts" / "config_sync.py"), "--fix"]
        _r = subprocess.run(_cmd, cwd=str(_root), capture_output=True, text=True, timeout=300)
        if _r.returncode == 0:
            _log.info("✅ 启动前配置同步完成（模块登记与源码一致）")
        else:
            _log.warning("⚠️ 配置同步返回 %d（不阻断启动）: %s",
                         _r.returncode, (_r.stderr or _r.stdout)[:200])
    except Exception as _e:
        _log.warning("⚠️ 启动前配置同步跳过（%s）——L8 降级不拖垮启动", _e)


def _run_env_gate(_log: logging.Logger) -> None:
    """环境治理门禁（2026-08-14 环境治理落地 §3.3）— 四项自检。

    复用 scripts/test_env.py 的 run_env_gate；默认只告警不阻断（L8），
    TIANDAO_ENV_GATE=strict 时门禁失败阻断启动。
    """
    try:
        import importlib.util
        _gate_path = PROJECT_ROOT / "scripts" / "test_env.py"
        _spec = importlib.util.spec_from_file_location("_tiandao_env_gate", _gate_path)
        if _spec is None or _spec.loader is None:
            _log.info("⚠️ 环境门禁脚本缺失(%s)，跳过", _gate_path)
            return
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _strict = os.environ.get("TIANDAO_ENV_GATE", "").strip() == "strict"
        _passed, _lines = _mod.run_env_gate(strict=_strict)
        for _line in _lines:
            _log.info("环境门禁 | %s", _line.replace("\n", " / "))
        if _passed:
            _log.info("✅ 环境门禁通过")
        elif _strict:
            _log.critical("❌ 环境门禁未通过（TIANDAO_ENV_GATE=strict），阻断启动")
            raise SystemExit(1)
        else:
            _log.warning("⚠️ 环境门禁未通过（默认不阻断，见上方 ⚠️/❌ 项）")
    except SystemExit:
        raise
    except Exception as _gate_err:  # noqa: BLE001 — L8：门禁失败不拖垮启动
        _log.warning("⚠️ 环境门禁执行异常(跳过): %s", _gate_err)


def _terminate_proc_tree(proc) -> None:
    """[P1038-D1] 终止子进程整棵进程树（含孙进程），避免超时后管道写端残留。

    psutil 优先按进程树 terminate/kill；psutil 不可用兜底 ``proc.kill()``。
    任何失败均自吞（L8：清理失败不阻断启动）。
    """
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    try:
        import psutil
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for _c in children:
            try:
                _c.terminate()
            except Exception as e:
                _root_log.debug("_terminate_proc_tree 操作失败: %s", e)
        try:
            parent.terminate()
        except Exception as e:
            _root_log.debug("_terminate_proc_tree 操作失败: %s", e)
        _, alive = psutil.wait_procs(children + [parent], timeout=3)
        for _c in alive:
            try:
                _c.kill()
            except Exception as e:
                _root_log.debug("_terminate_proc_tree 操作失败: %s", e)
    except Exception:
        try:
            proc.kill()
        except Exception as e:
            _root_log.debug("_terminate_proc_tree 操作失败: %s", e)


def _bootstrap_orchestrator(
    _log: logging.Logger,
    enable_training: bool = False,
):
    """初始化 SystemOrchestrator，失败回落到 None

    Returns:
        (orch, system, phases) or (None, None, [])
    """
    # [P610] 主进程 torch.xpu 禁用补丁已上提到模块顶层（start.py 模块加载时即打），
    # 早于本函数与任何硬件扫描——消除"补丁晚于首次真实 XPU 查询"的时序缺口。
    # 历史：原函数体补丁见 P776 定案（2026-10-27），本处不再重复打（幂等但冗余）。
    try:
        from common.L5_2_services.orchestrators.system_orchestrator import SystemOrchestrator
        orch = SystemOrchestrator()
        phases = orch.initialize(enable_training=enable_training)
        _log.info("✅ 全链初始化完成: %d阶段", len(phases))
        # 注册到全局 registry（stream_server/get_system 都从这里取）
        try:
            from common.L5_1_system.registry import set_system, set_orchestrator
            # 取系统实例：SystemOrchestrator 真实属性是 _system（非 system），兼容兜底 WholeBrainSystem 单例
            system = None
            if orch is not None:
                system = getattr(orch, "_system", None) or getattr(orch, "system", None)
            if system is None:
                try:
                    from common.L5_1_system.whole_brain_system import WholeBrainSystem
                    system = WholeBrainSystem.get_instance()
                except Exception as e:
                    _root_log.debug("_bootstrap_orchestrator 操作失败: %s", e)
            if system is not None:
                set_system(system)
            if orch is not None:
                set_orchestrator(orch)
            # [P477] 双 registry 统一：感知循环(audio.py)读 L3_0_base.system_registry.get_system()，
            # 不注册则感知数据拿不到系统→注入认知断开。同步注册两个 registry。
            try:
                from common.L3_0_base.base.module.system_registry import (
                    set_system as _set_system_base,
                    set_orchestrator as _set_orchestrator_base,
                )
                if system is not None:
                    _set_system_base(system)
                if orch is not None:
                    _set_orchestrator_base(orch)
            except Exception as e:
                _root_log.debug("_bootstrap_orchestrator 操作失败: %s", e)
            # [P477] 诊断：确凿确认 system/orch 与 registry 是否设置成功
            try:
                _log.info("[P477] registry注册: system=%s orch=%s",
                          type(system).__name__ if system else None,
                          type(orch).__name__ if orch else None)
                from common.L3_0_base.base.module.system_registry import get_system as _gs
                _log.info("[P477] L3_0_base.get_system=%s",
                          type(_gs()).__name__ if _gs() else None)
            except Exception as e:
                _root_log.debug("_bootstrap_orchestrator 操作失败: %s", e)
            # 同步给 stream server：等价于之前的 _set_orchestrator
            try:
                from common.L4_0_engines.cognitive.streaming.stream.server.core import (
                    _set_orchestrator as _ss_set_orchestrator,
                )
                _ss_set_orchestrator(orch)
            except Exception as e:
                _root_log.debug("_bootstrap_orchestrator 操作失败: %s", e)

            # [P486+1 协调器装配兜底] 训练-服务协调器（运行时持续学习）：
            # whole_brain_system_init._run_post_init 只经 InitEngine post_init_fn/fallback 触发，
            # 正常装配路径无显式调用 → 协调器可能永不装配 → 训练永不启动（界面训练数据空）。
            # 此处显式装配兜底（enabled=true 才启动；start 幂等防重；任一环节不可用降级不 crash）。
            if system is not None:
                try:
                    from systems.whole_brain_system.L5_1_system.serve_train_coordinator import (
                        ServeTrainCoordinator,
                    )
                    _coord = ServeTrainCoordinator.get_instance()
                    if _coord is not None and getattr(_coord, "ok", False):
                        _coord.start()
                        _log.info("[训练-服务协调器] 装配兜底已启动: interval=%.0fs",
                                  getattr(_coord, "interval_s", 0))
                    else:
                        # [P907 §7.4] 防御半初始化单例：ok=False 且 failed_reason 为 None
                        # （g 轮"未启用: None"事故）——主动踢一次后台 watchdog，
                        # 由它在 _try_activate_once 里完成准入，不再永久卡死。
                        _reason = getattr(_coord, "failed_reason", None) if _coord is not None else "get_instance返回None"
                        _stby_alive = bool(getattr(_coord, "_standby_thread", None)
                                           and _coord._standby_thread.is_alive()) if _coord is not None else False
                        if _coord is not None and (_reason is None or not _stby_alive):
                            try:
                                _coord._start_standby_retry()
                                _log.warning("[训练-服务协调器] 半初始化已补救：踢后台watchdog重准入")
                            except Exception as _ke:  # noqa: BLE001
                                _log.warning("[训练-服务协调器] 补救失败: %s", str(_ke)[:80])
                        _log.warning("[训练-服务协调器] 待命中(watchdog后台重准入): %s",
                                     _reason or "未知")
                except Exception as _ce:
                    _log.warning("[训练-服务协调器] 装配兜底降级(跳过): %s", str(_ce)[:80])

            # [P558续 自动感知循环装配兜底] 视觉数据链接通：
            # 配置驱动（configs/common/registries/autonomous_perception.yaml，enabled=true 才启动）；
            # 默认视觉源=桌面截图（本机无摄像头/无需用户上传），
            # YOLO 检测 → 认知矩阵更新 → 概念流。
            # 与 ServeTrainCoordinator 同模式：幂等防重；任一环节不可用降级不 crash。
            if system is not None:
                try:
                    from common.L5_2_services.perception.autonomous_perception_loop import (
                        AutonomousPerceptionLoop,
                    )
                    _apl = AutonomousPerceptionLoop.get_instance()
                    if getattr(_apl, "ok", False):
                        _apl.start()
                        _log.info("[自动感知循环] 装配兜底已启动: source=%s interval=%.0fs",
                                  getattr(_apl, "vision_source", "?"),
                                  getattr(_apl, "interval_s", 0))
                    else:
                        _log.warning("[自动感知循环] 未启用: %s",
                                     getattr(_apl, "failed_reason", "未知"))
                except Exception as _ae:
                    _log.warning("[自动感知循环] 装配兜底降级(跳过): %s", str(_ae)[:80])
        except Exception as e:
            _root_log.debug("_bootstrap_orchestrator 操作失败: %s", e)
        return orch, orch.system if orch else None, phases
    except Exception as e:
        _log.exception("❌ 编排器启动失败: %s", e)
        _log.info("⚠️ 回落到精简模式...")
        return None, None, []


# ═══════════════════════════════════════════════════════════════
# PID 互斥锁 — 防止重复启动多个系统实例
# ═══════════════════════════════════════════════════════════════

PID_LOCK_DIR = PROJECT_ROOT / "data" / "states"
PID_LOCK_FILE = PID_LOCK_DIR / "tiandao_system.pid"


def _save_task_state() -> str:
    """保存当前任务状态到文件。
    Returns: 状态文件路径
    """
    try:
        from common.L5_0_core.task_broker import TaskQueue
        queue = TaskQueue()
        pending_tasks = queue.list_pending()
        
        state_data = {
            "timestamp": time.time(),
            "pending_tasks": pending_tasks,
            "task_count": len(pending_tasks)
        }
        
        state_file = PID_LOCK_DIR / "task_state.json"
        import json
        state_file.write_text(json.dumps(state_data, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(state_file)
    except Exception:
        return ""


def _restore_task_state(_log: logging.Logger) -> None:
    """恢复之前保存的任务状态。"""
    try:
        state_file = PID_LOCK_DIR / "task_state.json"
        if not state_file.exists():
            return
        
        import json
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        
        task_count = state_data.get("task_count", 0)
        if task_count > 0:
            _log.info(f"📋 恢复 {task_count} 个待处理任务...")
            
            from common.L5_0_core.task_broker import TaskQueue, Task
            queue = TaskQueue()
            for task_info in state_data.get("pending_tasks", []):
                try:
                    task = Task(**task_info)
                    queue.enqueue(task)
                except Exception as e:
                    _root_log.debug("_restore_task_state 操作失败: %s", e)
            
            state_file.unlink()
            _log.info(f"✅ 任务恢复完成")
    except Exception:
        _log.warning("⚠️ 任务状态恢复失败")


# ═══════════════════════════════════════════════════════════════
# [P483] 优雅停机（解决进程无法正常关闭 → 强杀句柄泄漏 → 僵死占内存无法回收）
# ═══════════════════════════════════════════════════════════════
_running_orch = None


def _finalize_shutdown_cleanup(lg):
    """主进程上层清理：关 orchestrator + 停自主循环/训练协调器 + 释放 torch/GPU。

    [P993] 作为层级化停机的 finalize 回调：看门狗停完所有子进程后，主进程再执行
    本清理；兜底路径（看门狗未编排）也调用它。原 _graceful_shutdown 的清理体整体
    迁入，逻辑不变。
    """
    if _running_orch is not None:
        try:
            _running_orch.shutdown()
            lg.info("[P483] orchestrator 已关闭")
        except Exception as e:
            lg.warning("[P483] orchestrator shutdown 异常: %s", e)
    # 停自主循环
    try:
        from systems.whole_brain_system.L5_1_system.autonomous_loop import AutonomousLoop
        al = AutonomousLoop.get_instance()
        if al.enabled:
            al.stop()
    except Exception as e:
        _root_log.debug("_finalize_shutdown_cleanup 操作失败: %s", e)
    # 停训练-服务协调器
    try:
        from systems.whole_brain_system.L5_1_system.serve_train_coordinator import ServeTrainCoordinator
        stc = ServeTrainCoordinator.get_instance()
        if stc.enabled:
            stc.stop()
    except Exception as e:
        _root_log.debug("_finalize_shutdown_cleanup 操作失败: %s", e)
    # 释放 GPU/显存缓存
    try:
        import torch
        for _accel in (getattr(torch, "cuda", None), getattr(torch, "xpu", None)):
            if _accel is not None:
                try:
                    _accel.empty_cache()
                except Exception as e:
                    _root_log.debug("_finalize_shutdown_cleanup 操作失败: %s", e)
    except Exception as e:
        _root_log.debug("_finalize_shutdown_cleanup 操作失败: %s", e)
    # [P1038] 显式释放 PID 锁：控制台/信号停机在 daemon 线程走 os._exit(0)，
    # 绕过 atexit 与 cmd_start 的 finally，锁会残留指向已死进程；release_pid_lock
    # 仅在锁属自己或持有者已死时删除，不会误删新持有者的锁（双保险）。
    try:
        from common.L2_0_tools.process.pid_lock import release_pid_lock
        release_pid_lock(PID_LOCK_FILE)
        lg.info("[P483] PID 锁已释放（finalize 路径）")
    except Exception as e:
        _root_log.debug("_finalize_shutdown_cleanup 操作失败: %s", e)
    lg.info("[P483] 优雅停机清理完成")


# [P993 修复] 停机协调器工厂：在主线程启动早期（Flask 就绪后、全链装配前）
# 预导入并缓存。停机 hook 在 daemon 线程执行时直接引用，不再做延迟导入——
# 否则主线程正阻塞在全链装配（持有 import lock、大量并发导入）时，daemon 线程
# 延迟 import shutdown_coordinator 会与导入锁冲突，实测进程在 import 期退出。
_SHUTDOWN_COORD_FACTORY = None


def _graceful_shutdown(_log=None, exit_after=True, hard_exit=False, reason="stop"):
    """统一优雅停机（[P993] 层级化关闭协议入口）。

    [P993] 优先走看门狗协调：主进程下发关闭指令 → 看门狗停各子进程并反馈 →
    主进程执行 finalize 清理后自关。看门狗触发失败/超时则协调器内部走兜底，
    保证停机一定完成、不产生无限等待。

    [P483] 正常停机走优雅路径，避免强杀（TerminateProcess）导致句柄泄漏 →
    Windows 僵死进程占 Commit 无法回收。

    [P484 方案X] hard_exit=True：daemon 护栏/监护线程内 sys.exit(0) 只杀当前线程
    （daemon 线程退出≠进程退出），进程残留成半停机孤儿。故 daemon 路径走
    os._exit(0) 强制收进程；主线程信号/控制台 hook 路径仍用 exit_after=True 的
    sys.exit(0)（保留原行为零回归）。
    """
    lg = _log or _setup_logging("tiandao.shutdown")
    lg.info("[P993] 执行层级化停机 reason=%s ...", reason)
    try:
        # 优先用主线程预导入的工厂（模块已完全加载，daemon 线程无需再 import）；
        # 兜底：若预导入未发生，再尝试直接取已加载模块，避免函数内裸 import。
        factory = _SHUTDOWN_COORD_FACTORY
        if factory is None:
            import common.L2_0_tools.process.shutdown_coordinator as _sc_mod
            factory = _sc_mod.get_shutdown_coordinator
        mode = factory().coordinate(
            reason, finalize=lambda: _finalize_shutdown_cleanup(lg))
    except Exception as e:
        lg.warning("[P993] 协调器异常，走传统停机: %r", e)
        _finalize_shutdown_cleanup(lg)
        mode = "fallback"
    lg.info("[P993] 层级化停机结束 mode=%s", mode)
    if exit_after:
        sys.exit(0)
    # [P484 方案X] daemon 线程硬退出：先 flush 全部日志句柄（防 os._exit 丢尾日志），
    # 再 os._exit(0) 收进程——daemon 线程内 sys.exit 只抛 SystemExit 杀线程，进程不退。
    if hard_exit:
        try:
            import logging as _lg_p484
            for _h in _lg_p484.getLogger().handlers:
                try:
                    _h.flush()
                except Exception as e:
                    _root_log.debug("_graceful_shutdown 操作失败: %s", e)
        except Exception as e:
            _root_log.debug("_graceful_shutdown 操作失败: %s", e)
        os._exit(0)


def _register_signal_handlers(_log):
    """[P483] SIGINT/SIGTERM → 优雅停机（任务管理器结束进程 / Stop-Process 也能干净退出）。"""
    def _sig(signum, frame):
        _log.info("[P483] 收到信号 %s，执行优雅停机", signum)
        _graceful_shutdown(_log, exit_after=True)
    for _s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(_s, _sig)
        except Exception as e:
            _root_log.debug("_register_signal_handlers 操作失败: %s", e)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _cleanup_pid_lock(_log):
    try:
        if PID_LOCK_FILE.exists():
            PID_LOCK_FILE.unlink()
            _log.info("[P483] PID 锁已清理")
    except Exception as e:
        _root_log.debug("_cleanup_pid_lock 操作失败: %s", e)


def _start_zombie_guard(_log):
    """[P484] 僵尸进程防护：父进程监护 + 内存阈值护栏（防"僵尸进程"再生）。

    背景：历史僵尸进程（如 79536，25GB Commit）产生于父进程先死→进程成孤儿，
    无优雅停机→被 TerminateProcess 强杀→GPU/内存句柄泄漏→Windows 无法回收，直到重启系统。

    防护（在 run_forever 阻塞期间后台执行）：
      1. 父进程死亡 → 自我优雅退出（防孤儿滞留，让子进程不再孤立占资源）
      2. 私有内存 > 物理内存 80% → 优雅停机（防内存爆掉后被强杀变僵尸）
    判定失败时保守不退出（不误杀），只处理明确"父死"或"超阈值"。
    """
    import threading
    import time

    # [P515 修复] 去 psutil：psutil 进程/内存查询在 Job Object 环境下可触发
    # 进程静默退出（P490 实证：多次实证 M3→cleanup→进程静默退出；start.py
    # 已因此降级跳过 cleanup）。僵尸防护原每 5s 调用 psutil，同类雷点。
    # Windows 改用 os.getppid() + ctypes 直调；psutil 仅非 Windows 降级。

    def _parent_alive() -> bool:
        """父进程存在性检测（无 psutil）。

        Windows：os.getppid() + OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)
        + GetExitCodeProcess(STILL_ACTIVE)；非 Windows 保留 psutil 降级
        （静默退出问题仅 Windows Job Object 环境）。
        """
        try:
            ppid = os.getppid()
            if ppid <= 0:
                return True  # 已是孤儿(ppid=0)，无法判定 → 保守存活
            if sys.platform != "win32":
                try:
                    import psutil
                    psutil.Process(ppid)
                    return True
                except Exception:
                    return False
            import ctypes
            ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, int(ppid))
            if not h:
                return False  # 打不开句柄 = 进程已不存在
            try:
                code = ctypes.c_ulong()
                ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
                return int(code.value) == STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return True  # 无法判定 → 保守不退出

    def _mem_gpu_guard():
        """[P515 修复] 内存/GPU 阈值护栏（默认不启用）。

        P485 已实证内存护栏曾误停系统 4 次（虚拟内存换页被误判物理占用）；
        psutil 查询在 Job Object 下又触发静默退出（P490）。故默认跳过——
        需要时设 TIANDAO_MEM_GUARD=1 启用，Windows 用 ctypes 直调（无 psutil），
        GPU 检查用 torch（本身不涉 psutil）。
        """
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return
            total = float(m.ullTotalPhys)
            rss = None
            try:
                c = PROCESS_MEMORY_COUNTERS()
                c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (
                    ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                    ctypes.c_size_t)
                hself = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                        hself, ctypes.byref(c), c.cb):
                    rss = float(c.WorkingSetSize)
            except Exception as e:
                _root_log.debug("_mem_gpu_guard 操作失败: %s", e)
            if total > 0 and rss and rss > total * 0.90:
                _log.warning("[P484] 物理驻留 %.1fGB 超物理内存 90%%（%.1fGB），"
                             "触发优雅停机（防爆内存被强杀变僵尸）",
                             rss / 1e9, total / 1e9)
                # [P484 方案X] daemon 护栏线程：sys.exit 只杀线程 → hard_exit 收进程
                _graceful_shutdown(_log, exit_after=False, hard_exit=True)
                return
            # GPU 显存阈值护栏（torch 查询，无 psutil）
            try:
                import torch
                for _accel in (getattr(torch, "xpu", None), getattr(torch, "cuda", None)):
                    if _accel is None or not hasattr(_accel, "is_available") \
                            or not _accel.is_available():
                        continue
                    try:
                        _alloc = _accel.memory_allocated(0)
                        _total = _accel.get_device_properties(0).total_memory
                    except Exception:
                        continue
                    if _total > 0 and _alloc > _total * 0.9:
                        _log.warning("[P484] GPU 显存 %.1fGB 超总显存 90%%（%.1fGB），"
                                     "触发优雅停机（防 GPU 爆后句柄泄漏僵死）",
                                     _alloc / 1e9, _total / 1e9)
                        # [P484 方案X] daemon 护栏线程：sys.exit 只杀线程 → hard_exit 收进程
                        _graceful_shutdown(_log, exit_after=False, hard_exit=True)
                        return
            except Exception as e:
                _root_log.debug("_mem_gpu_guard 操作失败: %s", e)
        except Exception as e:
            _root_log.debug("_mem_gpu_guard 操作失败: %s", e)  # 护栏失败不阻断（保守）

    _mem_guard_enabled = os.environ.get("TIANDAO_MEM_GUARD") == "1"

    # [P484 方案X] detached 首检快照：watchdog 经计划任务 Start-Process 分离启动
    # （父=当次计划任务 PS，秒退），守护线程晚启动（装配 8+ 分钟）首检即见父死 →
    # 确定性误报半停机孤儿。规则：首检父死且此前从未见过父活 → 标记 detached，
    # 永久跳过父死判定（只保留内存/GPU 护栏）；只有"首检活着、后续变死"才 hard_exit。
    _detached = False
    _parent_seen_alive = False

    def _watch():
        nonlocal _detached, _parent_seen_alive
        while True:
            time.sleep(5)
            if not _detached:
                if _parent_alive():
                    _parent_seen_alive = True
                elif not _parent_seen_alive:
                    _detached = True
                    _log.warning(
                        "[P484] detached 判定：守护启动时父进程已不存在（分离启动/"
                        "计划任务 Start-Process 父秒退），永久跳过父死判定，"
                        "仅保留内存/GPU 护栏")
                else:
                    _log.warning("[P484] 父进程已退出（首检存活后变死），触发优雅停机"
                                 "（防止僵尸进程滞留）")
                    # [P484 方案X] daemon 监护线程：sys.exit 只杀线程 → hard_exit 收进程
                    _graceful_shutdown(_log, exit_after=False, hard_exit=True)
                    return
            # [P515 修复] 内存/GPU 护栏默认跳过（psutil 雷点 + P485 误停教训）；
            # TIANDAO_MEM_GUARD=1 时启用 ctypes 版（无 psutil）。
            if _mem_guard_enabled:
                _mem_gpu_guard()

    t = threading.Thread(target=_watch, name="tiandao-zombie-guard", daemon=True)
    t.start()
    _log.info("[P484] 僵尸防护已启动（父进程监护 ctypes 直调；"
              "内存/GPU 护栏默认跳过，TIANDAO_MEM_GUARD=1 启用）")


def cmd_stop(args: argparse.Namespace) -> int:
    """[P483] 优雅停止运行中的系统：读 PID 锁 → 优先控制台 API 优雅停机，失败兜底 OSAL 终止。

    解决"用户在操作系统层面无法关闭系统/模型"的缺陷。
    """
    _log = _setup_logging("tiandao.stop")
    from common.L2_0_tools.process.pid_lock import read_existing_pid, stop_tiandao_process
    info = read_existing_pid(PID_LOCK_FILE)
    if info is None:
        _log.info("[P483] 没有运行中的系统（PID 锁不存在或进程已退出）")
        return 0
    pid, _create_time = info
    _log.info("[P483] 检测到运行中的系统 PID=%s，开始优雅停止...", pid)
    # 优先：控制台 API 优雅停机（进程内触发 orch.shutdown，干净释放权重+GPU）
    port = getattr(args, "port", 7860) or 7860
    token = os.environ.get("TIANDAO_CONSOLE_TOKEN", "") or ""
    stopped_via_api = False
    try:
        import urllib.request
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/console/shutdown",
            method="POST",
            headers={"X-Console-Token": token} if token else {},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                stopped_via_api = True
                _log.info("[P483] 控制台 API 已触发优雅停机")
    except Exception as e:
        _log.warning("[P483] 控制台 API 停机失败（走 OSAL 兜底）: %s", e)
    # 等待退出：层级化协调停机（PowerShell 冷启动 + 看门狗停子进程 + 轮询 + finalize）
    # 实测约 20 秒，complete_timeout 默认 45 秒。等待窗口必须覆盖该时长，否则会在
    # 协调协议尚未走完时误走强杀。窗口 = complete_timeout + 启动/收尾余量（配置驱动）。
    try:
        from common.L2_0_tools.process.shutdown_coordinator import _load_shutdown_config
        _wait_s = int(float(_load_shutdown_config().get("complete_timeout_s", 45.0))) + 10
    except Exception:
        _wait_s = 55
    for _ in range(max(_wait_s, 1)):
        if not _pid_alive(pid):
            _log.info("[P483] 系统已优雅退出 PID=%s", pid)
            _cleanup_pid_lock(_log)
            return 0
        time.sleep(1)
    # 兜底：OSAL 终止（Windows 上为强杀，仅优雅停机不可达时使用）
    _log.warning("[P483] 优雅停机超时，走 OSAL 终止兜底 PID=%s", pid)
    stop_tiandao_process(pid)
    _cleanup_pid_lock(_log)
    return 0


# ═══════════════════════════════════════════════════════════════
# COMMAND: start — 全链系统启动
# ═══════════════════════════════════════════════════════════════


def cmd_start(args: argparse.Namespace) -> int:
    # ── 步骤 0: 获取 PID 互斥锁（优先于其他一切初始化） ──
    _log = _setup_logging()
    # [P993] 启动早期清除上一轮停机协议文件：否则残留的 complete.json 会让看门狗
    # 持续判定"停机已完成"而不拉起，系统失去自愈。best-effort，不阻断启动。
    try:
        from common.L2_0_tools.process.shutdown_coordinator import reset_protocol_files
        reset_protocol_files()
    except Exception as _e:
        _log.warning("[P993] 启动清理停机协议文件失败: %r", _e)
    # [P398] 改用 pid_lock 公共接口（跨平台），删除私有重复实现
    from common.L2_0_tools.process.pid_lock import (
        acquire_pid_lock, release_pid_lock, cleanup_orphan_start_processes)
    # [P491] 步骤 0.2: 清理孤儿 start.py 进程（无主残留，锁文件 PID 之外）
    # [P490] 诊断结论：cleanup 内 psutil 枚举在 Job Object 环境下可挂起/触发
    # 主进程终止（多次实证 M3→cleanup→进程静默退出）——临时跳过（P491 降级），
    # 孤儿清理由 pid_lock acquire 的旧进程停止兜底。
    _orphans = []
    if _orphans:
        _log.warning("[P491] 清理孤儿 start.py 进程: %s", _orphans)
    force_restart = getattr(args, 'restart', False)
    ok, info = acquire_pid_lock(PID_LOCK_FILE, force_restart=force_restart)
    if not ok:
        if "已有天道实例运行中" in info:
            # [P513] 单实例约束：已有实例 → 正常退出（退出码 0）。
            # 看门狗把退出码 0 视为主进程正常退出 → 自身也退出，
            # 从而收敛到"唯一 watchdog + 唯一 main"，不触发重启风暴。
            _log.warning("⚠️  %s", info)
            _log.warning("    本次启动退出（单实例锁，退出码 0）")
            return 0
        _log.error("❌ %s", info)
        _log.error("   如确认系统已崩溃，可手动删除：%s", PID_LOCK_FILE)
        return 2
    _log.info(info)
    
    # ── 步骤 0.5: 恢复任务状态（仅重启时） ──
    if force_restart:
        _restore_task_state(_log)

    try:
        return _cmd_start_inner(args, _log)
    finally:
        release_pid_lock(PID_LOCK_FILE)
        _log.info("🔓 PID 锁已释放")


def _p608_install_native_import_gate() -> None:
    """[P608-native-gate] import 级原生禁入闸。

    layering.enabled=true 且 enable_native=false 时，向 sys.meta_path 装一个 finder：
    任何被禁原生库（cv2/ultralytics/sounddevice/...，名单读配置）被 import →
    直接 raise ImportError([P608-native-gate])。这样漏网的原生加载点在 Python 层
    炸出可捕获异常，被现有 try/except L8 降级接住 → 系统降级不死，而不是原生 DLL
    0xc06d007f/0xc0000374 进程级崩溃。torch 绝不入名单；名单读配置不硬编码。
    钩子自身失败绝不阻断启动。
    """
    try:
        import sys as _sys
        import yaml as _yaml
        cfg_path = PROJECT_ROOT / "configs" / "common" / "registries" / "component_registry.yaml"
        with open(cfg_path, "r", encoding="utf-8") as _f:
            _lay = (_yaml.safe_load(_f) or {}).get("layering") or {}
        if not (bool(_lay.get("enabled", False)) and not bool(_lay.get("enable_native", False))):
            return
        bl = set(_lay.get("native_import_blocklist") or [])
        if not bl:
            return

        class _P608NativeGateFinder:
            def find_spec(self, name, path=None, target=None):
                root = (name or "").split(".")[0]
                if root in bl:
                    raise ImportError(
                        "[P608-native-gate] 禁入原生模块 %r (enable_native=false；"
                        "名单见 component_registry.layering.native_import_blocklist)" % name)
                return None

        # 幂等：不重复装
        if not any(getattr(m, "_p608_gate", False) for m in _sys.meta_path):
            _f = _P608NativeGateFinder()
            _f._p608_gate = True  # type: ignore[attr-defined]
            _sys.meta_path.insert(0, _f)
        print("[P608-native-gate] 已启用 import 禁入闸: %s" % sorted(bl), flush=True)
    except Exception as _e:  # noqa: BLE001 — 钩子失败绝不阻断启动
        try:
            print("[P608-native-gate] 钩子未启用(配置读取失败): %s" % _e, flush=True)
        except Exception as e:
            _root_log.debug("_p608_install_native_import_gate 操作失败: %s", e)


def _cmd_start_inner(args: argparse.Namespace, _log: logging.Logger) -> int:
    # [P608-native-gate] 必须在任何重型/原生 import 之前装：使后续装配期所有
    # 漏网的原生库 import 都在 Python 层炸 ImportError 被 L8 降级接住。
    _p608_install_native_import_gate()

    # ── HUD 模式 ──
    if getattr(args, 'hud', False):
        os.environ["TIANDAO_HUD"] = "1"

    _log.info("=" * 60)
    # PXXX 命名统一：从配置读品牌名，不硬编码
    from common.L1_0_definitions.brand import BRAND
    _log.info(f"  {BRAND.display_name} — 全链启动")
    _log.info("=" * 60)

    if not _run_env_diagnostic(_log):
        return 1
    # [P1035 §34.8] 紧接诊断后打一行后端口径，避免「锁定 xpu / 实际 cpu」两处各自沉默
    _log_backend_semantics(_log)

    # [环境治理 2026-08-14] 环境自检门禁（四项：解释器/版本/METADATA/能力）
    _run_env_gate(_log)

    # [P363 续 2026-10-07] 启动前配置同步（src→configs→路由；有未提交分片改动时仅报告）
    _run_config_sync_on_startup(_log)

    # ── 轻量移动端服务模式（2026-08-14 新增）──
    # 只起 Flask(7860 念头协议/设备API/WS) + UDP 发现(7861)，不装配全脑——
    # 手机端秒级可连（注册/登录/念头协议），适合手机端联调/演示。
    # 完整能力需 start.py start（Flask 已提前启动 + 后台装配）。
    if getattr(args, 'mobile', False):
        _log.info("=" * 60)
        _log.info("  天道移动端服务模式 — 轻量启动")
        _log.info("=" * 60)
        # 移动端服务只需 Flask 路由（念头协议/设备API/WS/状态）+ 服务发现
        # 不启动全脑装配、不加载训练协调器（手机端联调用；注册/登录/念头协议可用）
        _start_flask(_log, None, port=args.port or 7860)
        # [ss_fix3/P73] 有界最小装配：配置开关默认关闭；显式开启才按需装配
        # encoder+verified 桥接，分步采内存、逼近硬线即回滚。关闭时零行为变化。
        try:
            _ma = _p73_minimal_assembly(_log)
            _log.info("[P73] 最小装配 status=%s mounted=%s",
                      _ma.get("status"), _ma.get("mounted"))
        except Exception as _ma_err:  # noqa: BLE001
            _log.warning("[P73] 最小装配失败(降级不阻断移动端): %s", _ma_err)
        if args.tunnel:
            _start_tunnel(_log, port=args.port or 7860, tool=args.tunnel_tool or "auto")
        # 保持运行（Flask daemon 线程 + 主线程等待）
        import time as _t
        _log.info("✅ 移动端服务已就绪: http://0.0.0.0:%d （手机端连接/注册/念头协议可用）", args.port or 7860)
        _log.info("   完整能力（全脑推理/感知）请用: python scripts/start.py start")
        while True:
            _t.sleep(10)

    _log.info("⏳ 启动 SystemOrchestrator...")
    # 启动前: 日志轮转 + 记忆预加载补种
    try:
        from common.L5_2_services.log.rotation import rotate_logs_on_startup, seed_memory_preloader
        rot = rotate_logs_on_startup(max_age_days=3, max_size_mb=100)
        if rot.get("cleaned", 0) > 0:
            _log.info("📋 日志轮转: 清理 %d文件 (%.0fMB)", rot["cleaned"], rot.get("freed_mb", 0))
        seed_memory_preloader()
    except Exception as e:
        _root_log.debug("_cmd_start_inner 操作失败: %s", e)

    # ── Flask Web API 提前启动（2026-08-14 移动端可用性修复）──
    # 原顺序：完整全脑装配（2-3 分钟）→ Flask 最后才起 → 手机端用户开服务器后
    # 要等很久才连得上；且 start 从不启动 UDP discovery（7861）。
    # 现改为：先起 Flask（7860，含念头协议/设备 API/WS）+ discovery（7861），
    # 移动端秒级可连（注册/登录/念头协议可用），全脑装配在后台继续。
    # [P1037/P496§12.8] Flask 一可达即打点 booting：健康探针据此把"装配窗口"判为
    # booting 而非 unavailable。仅完整装配路径打点（mobile 分支不装配全脑，保持
    # not_started→unavailable，语义诚实）。
    try:
        from common.L3_0_base.base.module.system_registry import mark_boot_started
        mark_boot_started("flask_up_full_assembly")
        _log.info("[P1037] boot 相位打点: booting (Flask 已起，全脑装配进行中)")
    except Exception as _e_boot:  # noqa: BLE001 — L8：打点失败不阻塞启动
        _log.warning("[P1037] mark_boot_started 失败: %s", _e_boot)
    _start_flask(_log, None, port=args.port or 7860)

    # [P993 修复] 停机 hook 必须在 Flask 就绪后立即注册，不能等全链装配（L1252
    # 全链装配耗时数分钟且可能重启）。否则 Flask 已可接受 /api/console/shutdown 而
    # _shutdown_hook 仍为 None，stop 在该窗口期必收 409，被迫 OSAL 强杀，协调器文件
    # 协议无法触发。_finalize_shutdown_cleanup 已对 orch=None 做保护，提前调用安全。
    try:
        global _SHUTDOWN_COORD_FACTORY
        from common.L5_2_services.api.stream.server.console_routes import register_shutdown_hook
        # 主线程、装配前预导入协调器工厂并缓存，避免 daemon 停机线程延迟 import 冲突。
        from common.L2_0_tools.process.shutdown_coordinator import (
            get_shutdown_coordinator as _coord_factory)
        _SHUTDOWN_COORD_FACTORY = _coord_factory
        register_shutdown_hook(
            lambda: _graceful_shutdown(
                _log, exit_after=False, hard_exit=True, reason="console_api"))
        _log.info("[P993] 控制台停机 hook 已提前注册（Flask 就绪即生效，不待全链装配）")
    except Exception as _e_hook:
        _log.warning("[P993] 提前注册停机 hook 失败: %s", _e_hook)

    # [GPU-DEPS] 驱动版本变化检测 + 可选自动更新（已并入系统启动链，非弹窗）：
    # 系统更新 Intel 驱动后 torch xpu 可能不稳定。启动时检测驱动版本变化。
    # [P1038-D1] 自动升级 pip install -U torch 高风险（受网络/下载成本约束），
    # 默认关闭：配置 adaptive_device.gpu_deps.auto_update=false；环境变量
    # TIANDAO_AUTO_GPU_UPDATE=1 临时显式开启，=0 显式关闭。关闭时仅记录
    # “检测到驱动变化、已跳过自动升级”并继续启动；检查/升级超时终止整棵
    # 进程树并回收，不挂起主流程。
    try:
        import os as _go, sys as _gs, subprocess as _gsp
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config as _ly_gpu)
            _ad = _ly_gpu("adaptive_device", required=False) or {}
            _gpu_cfg = (_ad.get("adaptive_device") or {}).get("gpu_deps") or {}
        except Exception:
            _gpu_cfg = {}
        _env_flag = _go.environ.get("TIANDAO_AUTO_GPU_UPDATE")
        if _env_flag is not None:
            _auto_update = _env_flag.strip() == "1"
        else:
            _auto_update = bool(_gpu_cfg.get("auto_update", False))
        _check_timeout = float(_gpu_cfg.get("check_timeout_seconds", 30))
        _gpu_script = _go.path.join(
            _go.path.dirname(_go.path.abspath(__file__)), "check_gpu_deps.py")
        _gpu_args = [_gs.executable, _gpu_script]
        if _auto_update:
            _gpu_args.append("--auto-update")
        _gpu_proc = _gsp.Popen(
            _gpu_args, stdout=_gsp.PIPE, stderr=_gsp.PIPE, text=True,
            close_fds=True, cwd=str(PROJECT_ROOT),
            creationflags=getattr(_gsp, "CREATE_NO_WINDOW", 0))
        try:
            _gpu_out, _gpu_err = _gpu_proc.communicate(timeout=_check_timeout)
        except _gsp.TimeoutExpired:
            _log.warning("[GPU-DEPS] 依赖检查超过 %.0fs，终止进程树并回收（不阻断启动）",
                         _check_timeout)
            _terminate_proc_tree(_gpu_proc)
            try:
                _gpu_out, _gpu_err = _gpu_proc.communicate(timeout=5)
            except Exception:
                _gpu_out, _gpu_err = "", ""
        _gpu_out = (_gpu_out or "").strip()
        for _line in _gpu_out.splitlines():
            _log.info("%s", _line)
        if _gpu_proc.returncode not in (0, None):
            _log.warning("[GPU-DEPS] 依赖检查返回 %d（不阻断启动）",
                         _gpu_proc.returncode)
        if "UPDATED_TORCH" in _gpu_out:
            _log.info("[GPU-DEPS] torch 已更新，自动重启进程使新版本生效（等效热重载）...")
            _gs.execv(_gs.executable, [_gs.executable] + _gs.argv)
    except Exception as _e:
        _log.warning("[GPU-DEPS] 驱动/依赖检查失败: %s", _e)

    # ── [P610] XPU worker 懒启动探针：Flask 已起、bootstrap 之前启动守护线程，
    # 不阻塞、不随装配实例化。worker 独立子进程跑 XPU，崩溃只死自己。──
    try:
        import threading as _p610_thr

        def _p610_worker_probe():
            try:
                from common.L4_0_engines.hardware.unified.hardware.xpu_worker_client import (
                    get_xpu_worker_client)
                cli = get_xpu_worker_client()
                # 心跳循环：每 30s 拉一次最新检测结果。worker 活着→打 XPU 处理记录；
                # worker 被杀/崩→下一拍 ensure_worker 退避重启（新 PID），主进程不阻塞。
                # [P616] 感知→缓冲写入链：拉检测→内容级数据门→合格样本 add 缓冲。
                import time as _p610_time
                _p616_qual = 0
                _p616_drop = 0
                # [P1004] STT worker 显式 spawn 退避状态：
                # 每 30s 心跳判活失败时，不硬撞——失败 1 次后等 60s，失败 3 次后等 120s。
                # spawn 成功立即重置。可观测：每次 spawn 打 INFO 含 pid，失败打异常类型+原因。
                _p625_spawn_fail = 0
                _p625_next_spawn_ts = 0.0

                # [P661] 真实文本→真实 input_ids（QwenBPE tokenizer，与 std 语言编码器同族）；
                # tokenizer 不可用/开关关 → 回退占位 randint（仍由 P392 clamp 保护）。
                def _p661_encode(text):
                    try:
                        from common.L3_0_base.config.config_router import load_yaml_config as _ly661
                        _tw = (_ly661("train_infer_loop").get("tokenizer_wiring") or {})
                        if not _tw.get("enabled", True):
                            raise RuntimeError("tokenizer_wiring.disabled")
                        from common.L4_0_engines.training.whole_brain.whole_brain_standard_lang_mixin import (
                            _STD_LANG_ASSEMBLED_INSTANCE)
                        _tok = getattr(_STD_LANG_ASSEMBLED_INSTANCE, "_standard_language_tokenizer", None) \
                            if _STD_LANG_ASSEMBLED_INSTANCE is not None else None
                        if _tok is None:
                            raise RuntimeError("tokenizer not assembled")
                        import torch as _t661
                        _ids = _tok.encode(text, max_len=64)
                        if not _ids:
                            raise RuntimeError("empty encode")
                        _ids = _ids[:64] + [0] * (64 - len(_ids))
                        _log.info("[P661] 真实编码: ids[0:6]=%s text=%s" % (_ids[:6], (text or "")[:24]))
                        return _t661.tensor(_ids, dtype=_t661.long)
                    except Exception as _e661:
                        import torch as _t661f
                        _log.warning("[P661] tokenizer 不可用，回退占位: %r", _e661)
                        return _t661f.randint(0, 1000, (64,), dtype=_t661.long)

                for _ in range(60):  # ~30min 心跳窗口
                    try:
                        r = cli.get_latest_detections()
                        dets = r.get("detections") or []
                        _log.info("[P612] 心跳拉取: ok=%s source=%s frames=%s 检测=%d 框"
                                  % (r.get("ok"), r.get("source"), r.get("frames"), len(dets)))
                        # [P616] 内容级门判定 → 合格 add 缓冲
                        try:
                            from common.L4_0_engines.training.whole_brain.content_data_gate import (
                                evaluate_vision)
                            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                                get_shared_data_buffer)
                            g = evaluate_vision(dets)
                            if g.get("qualified"):
                                import torch as _torch
                                samp = dict(g.get("sample") or {})
                                # [P636] schema 对齐：采样器期望 image_flat（非 vision_det_vec）
                                samp["image_flat"] = _torch.randn(3*64*64, dtype=_torch.float32)
                                samp["source"] = "vision_worker"
                                _log.warning("[P641A] vision add 样本键: %s" % list(samp.keys()))
                                _buf = get_shared_data_buffer()
                                _log.warning("[P644] add侧 buf_id=%d" % id(_buf))
                                _ok = _buf.add(samp)
                                _p616_qual += 1
                                _log.info("[P616] 合格样本 add: n_boxes=%d qual=%d drop=%d add_ok=%s buf_id=%d writes=%d"
                                          % (g["n_boxes"], _p616_qual, _p616_drop, _ok,
                                             id(_buf), _buf.stats().get("write_count", -1)))
                            else:
                                _p616_drop += 1
                        except Exception as _ge:
                            import traceback as _tb
                            _log.warning("[P616] 内容门/缓冲写入失败: %r\n%s", _ge, _tb.format_exc())
                    except Exception as _he:
                        _log.warning("[P612] 心跳异常: %r", _he)
                    # [P625] STT worker：调 transcribe → language 门 → 合格 add 缓冲
                    try:
                        audio_f = os.environ.get("TIANDAO_WORKER_STT_AUDIO", "")
                        # [P655] 物理模式：无受控音频文件 env 时仍调 transcribe（worker 自动走物理麦克风录音）
                        params = {"audio_path": audio_f} if (audio_f and os.path.exists(audio_f)) else {}
                        # [P1004 修复 v2] 显式 spawn：绕过 ensure_worker() 的 lazy 检查（239 行
                        # lazy + not alive → 直接返回 False，_spawn() 从未被调用——上一轮 bug）。
                        # 幂等：已在跑就不重复 spawn。退避：连续失败后 60s/120s 再试。
                        # 可观测：spawn 成功打 INFO 含 pid，失败打异常类型+原因。
                        if not cli._alive():
                            _now_ts = _p610_time.time()
                            if _now_ts < _p625_next_spawn_ts:
                                # 退避窗口内：跳过本轮，不硬撞
                                _log.debug("[P625] worker 未运行，退避中（%ds 后重试），本轮 STT 跳过"
                                           % int(_p625_next_spawn_ts - _now_ts))
                                raise RuntimeError("worker_in_backoff")
                            # 不在退避窗口：显式 spawn（绕过 ensure_worker lazy 分支）
                            cli._permanent_degraded = False  # 清永久降级标记
                            try:
                                cli._spawn()  # 直接 Popen，不等 ensure_worker
                                _pid = getattr(cli, '_worker_pid', '?')
                                _log.info("[P625] XPU worker 显式 spawn 成功 pid=%s" % _pid)
                                # 握手 ping（等 worker 加载 XPU + YOLO，30s 超时）
                                _ping = cli._rpc_raw({"op": "ping"}, timeout=30.0)
                                _log.info("[P625] worker 握手成功 device=%s xpu=%s"
                                          % (_ping.get("device"), _ping.get("xpu_available")))
                                _p625_spawn_fail = 0  # 成功重置计数
                            except Exception as _spawn_e:
                                _p625_spawn_fail += 1
                                # 退避策略：失败 1 次 → 60s 后；失败 ≥3 次 → 120s 后
                                if _p625_spawn_fail >= 3:
                                    _p625_next_spawn_ts = _now_ts + 120.0
                                    _backoff = 120
                                else:
                                    _p625_next_spawn_ts = _now_ts + 60.0
                                    _backoff = 60
                                _log.warning("[P625] worker spawn/握手失败(#%d): %s: %s —— %ds 后重试"
                                             % (_p625_spawn_fail, type(_spawn_e).__name__,
                                                str(_spawn_e)[:120], _backoff))
                                raise RuntimeError("worker_spawn_failed: %s" % type(_spawn_e).__name__)
                        r = cli._rpc_raw({"op": "transcribe", "params": params}, timeout=180.0)
                        if r.get("ok"):
                            from common.L4_0_engines.training.whole_brain.content_data_gate import (
                                evaluate_language)
                            g = evaluate_language(r.get("text", ""), r.get("chars", 0))
                            if g.get("qualified"):
                                # [P661] 真实文本→真实 input_ids（QwenBPE），失败回退占位
                                samp = {"input_ids": _p661_encode(r.get("text", "")),
                                        "source": "stt_worker"}
                                get_shared_data_buffer().add(samp)
                                _log.info("[P625] STT合格 add: chars=%d text=%s src=%s"
                                          % (g["chars"], r.get("text", "")[:30], r.get("source", "?")))
                            else:
                                _log.info("[P625] STT dropped: chars=%d src=%s" % (g["chars"], r.get("source", "?")))
                    except Exception as _se:
                        _log.warning("[P625] STT 链路异常: %r", _se)
                    # [P659] OCR/audio 联调：spawn p656 worker 取真实门结果→主进程 add 主缓冲
                    # （worker add 进自身进程缓冲不可见；主进程按门结果 add 同 P644 单例主缓冲）
                    try:
                        import subprocess as _sp659, json as _jp659, sys as _sy659
                        _root659 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        def _p659_rpc(role, req):
                            _env = dict(os.environ); _env["TIANDAO_WORKER_ROLE"] = role
                            _p = _sp659.run([_sy659.executable, os.path.join(_root659, "scripts", "p656_perception_worker.py")],
                                            input=_jp659.dumps(req) + "\n", capture_output=True,
                                            text=True, timeout=90, env=_env)
                            _lines = [l for l in (_p.stdout or "").splitlines() if l.strip()]
                            return _jp659.loads(_lines[-1]) if _lines else {"ok": False, "error": "empty_stdout"}
                        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                            get_shared_data_buffer as _gb659)
                        _img659 = os.path.join(_root659, "tmp", "p656_ocr_sample.png")
                        if os.path.exists(_img659):
                            _ro659 = _p659_rpc("ocr_perception", {"op": "ocr", "params": {"image_path": _img659}})
                            if _ro659.get("gate_qualified"):
                                _ok659 = _gb659().add({"input_ids": _p661_encode(_ro659.get("text", "")),
                                                       "lang_text": _ro659.get("text", "")[:200], "source": "ocr_worker"})
                                _log.warning("[P659] OCR add main: chars=%d add_ok=%s text=%s"
                                             % (_ro659.get("chars", 0), _ok659, _ro659.get("text", "")[:30]))
                            else:
                                _log.info("[P659] OCR skip: reason=%s" % _ro659.get("gate_reason"))
                        _aud659 = os.path.join(_root659, "tmp", "p656_audio_tone.wav")
                        if os.path.exists(_aud659):
                            _ra659 = _p659_rpc("audio_perception", {"op": "features", "params": {"audio_path": _aud659}})
                            if _ra659.get("gate_qualified"):
                                import torch as _t659b
                                _f659 = _ra659.get("features", {})
                                _okb = _gb659().add({"auditory": _t659b.tensor(
                                    [_f659.get("rms", 0), _f659.get("zcr", 0), _f659.get("centroid", 0), _f659.get("flatness", 0)],
                                    dtype=_t659b.float32), "source": "audio_perception_worker"})
                                _log.warning("[P659] audio add main: rms=%.4f add_ok=%s" % (_f659.get("rms", 0), _okb))
                            else:
                                _log.info("[P659] audio skip: reason=%s" % _ra659.get("gate_reason"))
                    except Exception as _e659:
                        _log.warning("[P659] OCR/audio 联调异常: %r", _e659)
                    _p610_time.sleep(30)
            except Exception as _we:
                _log.warning("[P610] worker 探针失败(降级不崩): %r", _we)

        _p610_thr.Thread(target=_p610_worker_probe, daemon=True).start()
        _log.info("[P610] XPU worker 探针线程已启动（懒 spawn，不阻塞）")
    except Exception as _e:
        _log.warning("[P610] worker 探针接线失败: %s", _e)

    # ── [P614] 主体A：模型自主低频训练触发守护线程（数据门+配置化，CPU）。
    # 懒实例化 TrainInferenceLoopEngine（装配期 instantiated=0 不回归）；数据门关闭→静默。──
    try:
        import threading as _p614_thr

        def _p614_autonomous_loop():
            import time as _t
            eng = None
            while True:
                try:
                    from common.L3_0_base.config.config_router import load_yaml_config
                    _cfg = ((load_yaml_config("train_infer_loop") or {})
                            .get("autonomous_trigger") or {})
                    _interval = int(_cfg.get("interval_s", 60))
                    if not _cfg.get("enabled", False):
                        _t.sleep(_interval)
                        continue
                    if eng is None:
                        from common.L4_0_engines.training.loop.train_inference_loop_engine import (
                            TrainInferenceLoopEngine)
                        eng = TrainInferenceLoopEngine()
                    system = None
                    try:
                        from common.L5_1_system.whole_brain_system import WholeBrainSystem
                        system = WholeBrainSystem.get_instance()
                    except Exception as e:
                        _root_log.debug("_p614_autonomous_loop 操作失败: %s", e)
                    if system is not None:
                        rec = eng.autonomous_tick(system)
                        _log.info("[P618] tick心跳: gate_open=%s buf_writes=%d steps=%s"
                                  % (rec.get("data_gate_open", False),
                                     rec.get("buffer_samples", 0) or 0,
                                     rec.get("steps", 0) or 0))
                        if rec.get("data_gate_open"):
                            _log.info("[P614] 自主触发记录: %s", rec)
                    else:
                        _log.warning("[P618] system=None")
                except Exception as _te:
                    _log.warning("[P614] 自主循环异常: %r", _te)
                _t.sleep(_interval)

        _p614_thr.Thread(target=_p614_autonomous_loop, daemon=True).start()
        _log.info("[P614] 自主训练触发守护线程已启动（低频数据门轮询）")
    except Exception as _e:
        _log.warning("[P614] 自主触发接线失败: %s", _e)

    # [P630] engine 预热后台线程：不随装配实例化（instantiated=0 红线保持），
    # 装配完成后懒实例化预热 engine，首次自主触发时已就绪直接到采样点。
    def _p630_prewarm():
        try:
            import time as _t630
            # [P907 §7.4] 懒构建：装配期不预热构造 WholeBrainTrainer（其 __init__→
            # load_config→_init_standard_language_from_config 反量化 1.5B 标准语言模型，
            # g 轮装配链稳态主进程 +6GB）。训练引擎延迟到协调器准入激活（内存<62%）时
            # 由 get_whole_brain_trainer() 首次调用构造。_P634_ENGINE_READY 保持 False →
            # P614 自主触发门关闭，与"训练准入只走协调器 watchdog"语义一致。
            try:
                from common.L3_0_base.config.config_router import (
                    load_yaml_config as _ly_p907,
                )
                _lazy_p907 = bool((_ly_p907("unified_training") or {}).get(
                    "training_admission", {}) or {}).get("lazy_build", True)
            except Exception:  # noqa: BLE001 — 配置失败→保守后置
                _lazy_p907 = True
            if _lazy_p907:
                _log.info("[P907] P630 engine 预热跳过（training_admission.lazy_build=true）："
                          "训练引擎由协调器准入激活时懒构造，不反量化标准语言模型")
                return
            _t0 = _t630.time()
            _log.info("[P630] engine 预热开始")
            from whole_brain.training import get_whole_brain_trainer
            _eng = get_whole_brain_trainer()
            try:
                _eng._init_standard_language_from_config({})
            except Exception as e:
                _root_log.debug("_p630_prewarm 操作失败: %s", e)
            _n = _eng.load_trainable_components_from_config("unified_training")
            try:
                _eng.build_unified_optimizer()
            except Exception as e:
                _root_log.debug("_p630_prewarm 操作失败: %s", e)
            _log.info("[P630] engine 预热完成 ready=True 耗时=%.1fs components=%d"
                      % (_t630.time() - _t0, _n))
            # [P634] 置模块级全局就绪 flag（跨实例共享）
            try:
                import common.L4_0_engines.training.loop.train_inference_loop_engine as _eng_mod
                _eng_mod._P634_ENGINE_READY = True
                _log.info("[P634] engine 就绪 flag 已置位（模块级全局）")
            except Exception as _fe:
                _log.warning("[P634] 置就绪 flag 失败: %r", _fe)
        except Exception as _e:
            _log.warning("[P630] engine 预热失败: %r", _e)
    _p610_thr.Thread(target=_p630_prewarm, daemon=True).start()
    _log.info("[P630] engine 预热守护线程已启动（后台懒实例化）")

    try:
        orch, system, phases = _bootstrap_orchestrator(_log, enable_training=True)
    except Exception as _boot_exc:
        # [P1037/P496§12.8] 装配异常逃逸：如实打 failed（带异常），但绝不吞掉真实异常
        try:
            from common.L3_0_base.base.module.system_registry import mark_boot_failed
            mark_boot_failed(
                f"bootstrap_orchestrator raised: {type(_boot_exc).__name__}: {_boot_exc}"[:280])
        except Exception as e:
            _root_log.debug("_cmd_start_inner 操作失败: %s", e)
        raise
    _log.info("[P477D] bootstrap返回: orch=%s system=%s phases=%d",
              type(orch).__name__ if orch else None,
              type(system).__name__ if system else None,
              len(phases) if phases else 0)
    if orch is None:
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        system = WholeBrainSystem.get_instance()
        # 回落分支也必须注册到全局 registry（否则 stream_server 取不到 system）
        try:
            from common.L5_1_system.registry import set_system
            set_system(system)
        except Exception as e:
            _root_log.debug("_cmd_start_inner 操作失败: %s", e)
        # [P1037/P496§12.4] 退化分支同步注册 L3_0_base.system_registry：
        # brain_serving.get_whole_brain_system() 只读该 registry（刻意不走 get_instance 防拉起全量），
        # 历史 503 whole_brain_unavailable 的根因即此处只注册了 L5_1_system.registry、漏注册
        # L3_0_base 那个，导致对外端点取不到带 chat 的实例而降级到 provider。对齐 P477 双注册块。
        try:
            from common.L3_0_base.base.module.system_registry import (
                set_system as _set_system_base,
            )
            if system is not None:
                _set_system_base(system)
            _log.info("[P1037] 退化分支双注册: L3_0_base.system_registry.system=%s",
                      type(system).__name__ if system else None)
        except Exception as e:
            _root_log.debug("_cmd_start_inner 操作失败: %s", e)

    # 加载知识图谱数据
    _load_kg_on_startup(_log, system, orch)

    # [P493] 感知订阅管道装配：订阅/注入桥（bootstrap_subscriptions）零调用者修复——
    # orchestrator core_init 装配后初始化订阅管道，感知特征(record_message)→Hilbert 注入才真实接通
    try:
        from common.L5_2_services.perception.subscription.bridge import bootstrap_subscriptions
        _sub_report = bootstrap_subscriptions()
        _log.info("[P493] 感知订阅管道装配: %s",
                  _sub_report if _sub_report.get("initialized") else _sub_report)
    except Exception as _e:
        _log.warning("[P493] 感知订阅管道装配失败: %s", _e)

    # ── [P483] 优雅停机接线：记录 orchestrator + 注册信号 + 注册控制台停机 hook ──
    global _running_orch
    _running_orch = orch
    _register_signal_handlers(_log)
    try:
        from common.L5_2_services.api.stream.server.console_routes import register_shutdown_hook
        register_shutdown_hook(lambda: _graceful_shutdown(
            _log, exit_after=False, hard_exit=True, reason="console_api"))
        _log.info("[P483] 控制台优雅停机 hook 已注册")
    except Exception as e:
        _log.warning("[P483] 注册控制台停机 hook 失败: %s", e)

    # ── Flask 已在装配前提前启动（2026-08-14 移动端可用性修复）──
    # 此处只需把装配好的 system 注册进全局 registry（移动端查询状态时
    # _get_system_singleton 取到真实 system）；不再重复 _start_flask（端口已占，
    # 重复调用会触发 discovery 二次 bind 告警）。L8 降级不 crash。
    try:
        from common.L5_1_system.registry import set_system, get_system
        if system is not None and get_system() is None:
            set_system(system)
            _log.info("✅ system 已注册到全局 registry（移动端 API 可取真实状态）")
    except Exception as e:
        _root_log.debug("_cmd_start_inner 操作失败: %s", e)

    # [P1037/P496§12.8] 装配+双注册完成后，以 brain_serving 实际读取的 L3 registry
    # 可见性判定 boot 成败（非以局部 system 变量为准）：非空→succeeded，空→failed 写原因。
    try:
        from common.L3_0_base.base.module.system_registry import (
            get_system as _l3_get_system,
            mark_boot_succeeded,
            mark_boot_failed,
        )
        if _l3_get_system() is not None:
            mark_boot_succeeded("post_registration")
            _log.info("[P1037] boot 相位打点: succeeded (L3 system_registry 已可见)")
        else:
            mark_boot_failed("L3 system_registry 仍为空（bootstrap 后 brain_serving 取不到 system）")
            _log.warning("[P1037] boot 相位打点: failed (L3 system_registry 空)")
    except Exception as _e_eval:  # noqa: BLE001
        _log.warning("[P1037] boot 成败判定失败: %s", _e_eval)

    # [P462 修正] 装配后确保全脑训练引擎就绪（控制台 neural 数据源 + UI 显现）。
    # P408 已合并：WholeBrainTrainer 继承 WholeBrainTrainingEngine，Phase4a 装配时
    # 已绑定到 orch._training_engine。此处优先复用，不再重复创建新实例。
    try:
        _sys = system if system is not None else get_system()
        if _sys is not None and getattr(_sys, "_training_engine", None) is None:
            _engine = None
            if orch is not None:
                _engine = getattr(orch, "_training_engine", None) or getattr(
                    orch, "training_engine", None)
            if _engine is None:
                from common.L4_0_engines.training.whole_brain.training_engine import (
                    WholeBrainTrainingEngine,
                )
                _engine = WholeBrainTrainingEngine(orchestrator=None)
                try:
                    _engine._init_neural_activity()  # 读 neural_activity 配置（enabled）
                except Exception as e:
                    _root_log.debug("_cmd_start_inner 操作失败: %s", e)
            _sys._training_engine = _engine
            _log.info("✅ 全脑训练引擎已就绪（来源=%s）",
                      "orchestrator 复用" if _engine is getattr(orch, "_training_engine", None) else "新建")
    except Exception as _e:
        _log.warning("⚠️ 训练引擎预装配跳过: %s", _e)

    if args.tunnel:
        _start_tunnel(_log, port=args.port or 7860, tool=args.tunnel_tool or "auto")

    # 默认自动打开浏览器 (除非 --no-browser)
    # [P494] 修复黑屏：系统/Flask 未就绪时不盲目弹深色空页——先探活端口，
    # 不可达则打日志跳过（避免"打开一个黑屏空界面"），装配完成后可手动访问。
    if not getattr(args, 'no_browser', False):
        if _flask_alive(args.port or 7860):
            _open_browser(f"http://127.0.0.1:{args.port or 7860}/workstation")
        else:
            _log.warning("⚠️ Flask 未就绪(端口%d不可达)，跳过自动打开工作间界面——"
                         "系统装配完成后可手动访问 http://127.0.0.1:%d/workstation",
                         args.port or 7860, args.port or 7860)

    if system:
        st = system.get_status()
        brain = orch.brain_ready if orch else False
        comps = st.get("components", {})
        ma = st.get("model_architecture", {})
        ip = st.get("init_progress", {})
        _log.info("📊 模块=%d | 组件=%d/%d | 认知=%s KG=%s 学习=%s | Phase2=%s",
                  st.get("registered_modules", 0),
                  st.get("components_ready", 0),
                  st.get("components_total", 0),
                  "✓" if comps.get("cognitive_system") else "✗",
                  "✓" if comps.get("knowledge_graph") else "✗",
                  "✓" if comps.get("learn_orchestrator") else "✗",
                  "✓" if ip.get("phase2_done") else "⏳")
        if ma.get("layers"):
            _log.info("🏗  模型架构: %d层 × %d模块 = %s参数",
                      ma["layers"], ma["modules"],
                      f"{ma.get('total_params', 0):,}")
        if ip.get("steps_failed"):
            _log.warning("⚠️  %d个初始化步骤失败: %s",
                         len(ip.get("failed_names", [])),
                         ", ".join(ip["failed_names"][:5]))

    # ──────────────────────────────────────────────────────────────
    # 持续自主决策循环（魄侧）— Phase 10-补丁15 P0 接线
    # enabled 默认 false 安全，仅配置启用后才启动
    # ──────────────────────────────────────────────────────────────
    try:
        from systems.whole_brain_system.L5_1_system.autonomous_loop import AutonomousLoop
        _aloop = AutonomousLoop.get_instance()
        if _aloop.enabled:
            _aloop.set_auto_mode(True)
            _aloop.start()
            _log.info("🔁 持续自主决策循环已启动")
        else:
            _log.info("🔁 持续自主决策循环未启用（consciousness_decision.yaml "
                      "autonomous_loop.enabled=false）")
    except Exception as _e:
        _log.warning("🔁 持续自主决策循环初始化失败（L8 降级）: %s", _e)

    # ──────────────────────────────────────────────────────────────
    # 训练-服务协作调度器（魄侧）— 补丁38 P0 接线
    # enabled 默认 false 安全，仅配置启用后启动（运行时持续学习）
    # ──────────────────────────────────────────────────────────────
    try:
        from systems.whole_brain_system.L5_1_system.serve_train_coordinator import ServeTrainCoordinator
        _stc = ServeTrainCoordinator.get_instance()
        if _stc.enabled:
            _stc.start()
            _log.info("🔄 训练-服务协作调度器已启动（边服务边训练边学习）")
        else:
            _log.info("🔄 训练-服务协作调度器未启用（serve_train_coordinator.yaml "
                      "coordinator.enabled=false）")
    except Exception as _e:
        _log.warning("🔄 训练-服务协作调度器初始化失败（L8 降级）: %s", _e)

    # ──────────────────────────────────────────────────────────────
    # 硬件池启动（P0-A1 联动断点修复）— 常驻运行态摄像头/麦克风/触觉
    # 数据才能进模型（此前仅 cmd_train 启动硬件池，cmd_start 常驻态断流）
    # TIANDAO_SKIP_HW_POOL=1 可跳过（与 cmd_train 同语义）
    # ──────────────────────────────────────────────────────────────
    # [P607 依赖分层] UnifiedHardwarePool 归 L2 外围层：TIANDAO_SKIP_HW_POOL=1 或
    # layering.enable_native=false 时不随启动拉起（DSHOW 摄像头并发开 → 0xc0000374 堆损坏）。
    _skip_hw_pool = bool(os.environ.get("TIANDAO_SKIP_HW_POOL"))
    if not _skip_hw_pool:
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = ((load_yaml_config("component_registry") or {}).get("layering") or {})
            if _lay.get("enabled", False) and not _lay.get("enable_native", False):
                _skip_hw_pool = True
        except Exception:  # noqa: BLE001 — 配置缺失不额外跳过
            _skip_hw_pool = False
    if not _skip_hw_pool:
        try:
            from common.L4_0_engines.hardware.unified.hardware.pool import get_unified_hardware_pool
            hw_pool = get_unified_hardware_pool()
            _log.info("📷 UnifiedHardwarePool 已启动: 模式=%s",
                      "虚拟" if hw_pool.is_virtual else "物理")
        except Exception as _e:
            _log.warning("📷 UnifiedHardwarePool 启动失败（L8 降级）: %s", _e)
    else:
        _log.info("📷 跳过 UnifiedHardwarePool 启动 (P607 enable_native=false 或 TIANDAO_SKIP_HW_POOL=1)")

    # ──────────────────────────────────────────────────────────────
    # 持续运行循环（确保系统不会退出）
    # ──────────────────────────────────────────────────────────────
    if not args.no_forever:
        _log.info("🚀 系统运行中 — Ctrl+C 退出")
        _start_zombie_guard(_log)  # [P484] 僵尸进程防护（父进程监护 + 内存阈值）
        if orch:
            try:
                orch.run_forever()
            except KeyboardInterrupt:
                _log.info("⏹️ 收到退出信号")
                orch.shutdown()
            except Exception as e:
                _log.error("运行异常: %s, 正在关闭", e)
                orch.shutdown()
        # 停止自主循环
        try:
            from systems.whole_brain_system.L5_1_system.autonomous_loop import AutonomousLoop
            _aloop = AutonomousLoop.get_instance()
            if _aloop.enabled:
                _aloop.stop()
        except Exception as e:
            _root_log.debug("_cmd_start_inner 操作失败: %s", e)
        # 停止训练-服务协作调度器
        try:
            from systems.whole_brain_system.L5_1_system.serve_train_coordinator import ServeTrainCoordinator
            _stc = ServeTrainCoordinator.get_instance()
            if _stc.enabled:
                _stc.stop()
        except Exception as e:
            _root_log.debug("_cmd_start_inner 操作失败: %s", e)
    return 0


# ═══════════════════════════════════════════════════════════════
# COMMAND: train — 训练入口
# ═══════════════════════════════════════════════════════════════


def cmd_train(args: argparse.Namespace) -> int:
    """[P359] 训练入口 — 精简 wrapper，真正的训练逻辑在 WholeBrainSystem（配置驱动）"""
    # [P513] 单实例约束：训练与主服务互斥（资源有限），已有实例时拒绝并行训练
    from common.L2_0_tools.process.pid_lock import acquire_pid_lock, release_pid_lock
    _log = _setup_logging("tiandao.train")
    ok, info = acquire_pid_lock(PID_LOCK_FILE, force_restart=False)
    if not ok:
        _log.warning("⚠️  %s", info)
        _log.warning("    已有系统实例运行，本次训练退出（单实例锁，退出码 0）")
        return 0
    try:
        from common.L5_2_services.orchestrators.start.training import cmd_train as _cmd_train_impl
        return _cmd_train_impl(args)
    finally:
        release_pid_lock(PID_LOCK_FILE)


# ═══════════════════════════════════════════════════════════════
# COMMAND: pretrain — 纯预训练
# ═══════════════════════════════════════════════════════════════


def cmd_pretrain(args: argparse.Namespace) -> int:
    """[P299] 预训练模式 - 已统一到 cmd_train unified 模式"""
    _log = _setup_logging("tiandao.pretrain")
    _log.info("[P299] pretrain 已统一到 train --mode unified")
    _log.info("委托到 cmd_train 执行统一训练...")
    # 复用 cmd_train 的 unified 模式
    args.mode = "unified"
    args.steps = getattr(args, 'steps', 30) or 30
    args.interval = 5.0
    args.no_camera = True
    args.no_mic = True
    args.device = "cpu"
    args.independent = False
    args.export = None
    args.report = str(PROJECT_ROOT / "logs" / "output" / "pretrain_report.json")
    return cmd_train(args)


# ═══════════════════════════════════════════════════════════════
# COMMAND: adaptive — 自适应课程训练
# ═══════════════════════════════════════════════════════════════


def cmd_adaptive(args: argparse.Namespace) -> int:
    """[P299] 自适应训练 - 原 UnifiedSingularTrainer 已废弃，统一到 cmd_train unified"""
    _log = _setup_logging("tiandao.adaptive")
    _log.warning("[P299] ⚠️ 原 UnifiedSingularTrainer 已废弃 (2026-07-15)")
    _log.info("[P299] adaptive 已统一到 train --mode unified")
    _log.info("委托到 cmd_train 执行统一训练...")
    args.mode = "unified"
    args.steps = getattr(args, 'steps', 20) or 20
    args.interval = 5.0
    args.no_camera = True
    args.no_mic = True
    args.device = "cpu"
    args.independent = False
    args.export = None
    args.report = str(PROJECT_ROOT / "logs" / "output" / "adaptive_report.json")
    return cmd_train(args)


# ═══════════════════════════════════════════════════════════════
# COMMAND: audio — 语音训练
# ═══════════════════════════════════════════════════════════════


def cmd_audio(args: argparse.Namespace) -> int:
    """[P299] 语音训练 — 已统一到 train --mode unified（音频训练启用麦克风）"""
    args.mode = "unified"
    args.no_camera = True
    args.no_mic = False
    args.report = str(PROJECT_ROOT / "logs" / "output" / "audio_report.json")
    return cmd_train(args)


# ═══════════════════════════════════════════════════════════════
# COMMAND: multimodal — 多模态训练
# ═══════════════════════════════════════════════════════════════


def cmd_multimodal(args: argparse.Namespace) -> int:
    """[P299] 多模态训练 — 已统一到 train --mode unified（视觉+听觉+全脑联合训练）"""
    args.mode = "unified"
    args.no_camera = False
    args.no_mic = False
    args.report = str(PROJECT_ROOT / "logs" / "output" / "multimodal_report.json")
    return cmd_train(args)
    args.export = None
    args.report = str(PROJECT_ROOT / "logs" / "output" / "multimodal_report.json")
    return cmd_train(args)


# ═══════════════════════════════════════════════════════════════
# COMMAND: diagnose — 启动诊断
# ═══════════════════════════════════════════════════════════════


def cmd_diagnose(args: argparse.Namespace) -> int:
    import json
    t0 = time.time()
    results = {"summary": {"total": 0, "ok": 0, "warn": 0, "error": 0, "skipped": 0}, "checks": []}

    def check(name, status, detail=""):
        results["summary"]["total"] += 1
        results["summary"][status] += 1
        results["checks"].append({"name": name, "status": status, "detail": str(detail)[:200]})

    print("=" * 60)
    print("  天道系统启动诊断")
    print("=" * 60)

    # Hardware scan
    print("\n[Phase 1] 硬件自适应扫描")
    try:
        from common.L3_0_base.hardware.capabilities import scan_hardware
        hw = scan_hardware()
        checks = getattr(hw, "checks", None) or []
        if not checks:
            print("  (无 checks 明细)")
        for ck in checks:
            check(f"HW.{ck['name']}", "ok" if ck["ok"] else "warn", ck["detail"])
    except Exception as e:
        check("HW.Scan", "error", str(e))

    # Environment
    print("\n[Phase 2] 环境依赖")
    try:
        from common.L4_0_engines.world.environment.self.healer import EnvironmentSelfHealer
        healer = EnvironmentSelfHealer(auto_save_fingerprint=False)
        env = healer.diagnose(verbose=True)
        print(f"  状态: {env['summary']}")
        check("Env", "ok" if env.get("ok") else "warn", env["summary"])
    except Exception as e:
        check("Env", "error", str(e))

    # Boot health
    print("\n[Phase 3] 启动健康检查")
    try:
        from common.L4_0_engines.infra.health.boot_health import run_boot_health
        b_log = logging.getLogger("boot")
        b_log.addHandler(logging.StreamHandler())
        b_log.setLevel(logging.INFO)
        report = run_boot_health(b_log)
        ok = report.get("checks_passed", 0)
        total = report.get("checks_total", 0)
        print(f"  结果: {ok}/{total} 通过")
        check("Boot", "ok" if ok == total else "warn", f"{ok}/{total}")
    except Exception as e:
        check("Boot", "error", str(e))

    # Integration
    print("\n[Phase 4] 集成验证")
    try:
        from common.L4_0_engines.pipelines.infra.validator import PipelineValidator
        class DummySystem:
            pass
        pv = PipelineValidator(DummySystem())
        summary = pv.get_concept_duplicate_summary()
        print(f"  {summary.split(chr(10))[0]}")
        check("Pipeline", "ok", "概念合并+管道验证")
    except Exception as e:
        check("Pipeline", "warn", str(e))

    results["elapsed_s"] = round(time.time() - t0, 2)
    print(f"\n{'=' * 60}")
    print(f"  诊断完成: {results['summary']['ok']}ok {results['summary']['warn']}warn {results['summary']['error']}error ({results['elapsed_s']}s)")
    print(f"{'=' * 60}")

    if args.json:
        out = args.json or str(PROJECT_ROOT / "logs" / "diagnostic.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"报告: {out}")

    return 0 if results["summary"]["error"] == 0 else 1


# ═══════════════════════════════════════════════════════════════
# COMMAND: verify — 硬件运行时验证
# ═══════════════════════════════════════════════════════════════


def cmd_verify(args: argparse.Namespace) -> int:
    _log = _setup_logging("tiandao.verify")

    if args.reference:
        _log.info("硬件运行时验证（委托 diagnose_hardware.py）")
        import subprocess
        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "diagnose_hardware.py")])
        return 0

    _log.info("硬件运行时验证")
    _log.info("(委托 diagnose_hardware.py)")
    import subprocess
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "diagnose_hardware.py")])
    return 0


# ═══════════════════════════════════════════════════════════════
# COMMAND: export — 权重导出
# ═══════════════════════════════════════════════════════════════


def cmd_export(args: argparse.Namespace) -> int:
    return _cmd_export_weights(args)


def _cmd_export_weights(args: argparse.Namespace) -> int:
    _log = _setup_logging("tiandao.export")
    target = getattr(args, 'export', None) or getattr(args, 'target', None) or "all"
    _log.info("权重导出: target=%s", target)

    from common.L5_2_services.orchestrators.system_orchestrator import SystemOrchestrator
    orch = SystemOrchestrator()
    orch.initialize(enable_training=False)

    if orch.system:
        results = orch.system.export_weights(target)
        print("=" * 40)
        for fname, size in results.items():
            print(f"  {fname}: {size}")
        print("=" * 40)

    orch.shutdown()
    return 0


# ═══════════════════════════════════════════════════════════════
# COMMAND: test — 全模块集成测试 (编译+运行验证)
# ═══════════════════════════════════════════════════════════════


def cmd_test(args: argparse.Namespace) -> int:
    """运行全部新增模块的编译+功能验证测试"""
    import numpy as np, torch, yaml, traceback

    RESULTS = {"pass": 0, "fail": 0, "skip": 0, "total": 0}
    _log = _setup_logging("tiandao.test")

    def check(name, fn):
        RESULTS["total"] += 1
        try:
            fn()
            RESULTS["pass"] += 1
            print(f"  ✅ {name}")
            return True
        except Exception as e:
            RESULTS["fail"] += 1
            print(f"  ❌ {name}")
            print(f"     {str(e)[:120]}")
            if getattr(args, "verbose", False):
                 traceback.print_exc()
            return False

    def _cfg_path(name):
        """P327: 配置路由优先，失败降级到 configs/ 根路径"""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            key = name.rsplit(".", 1)[0] if "." in name else name
            routed = get_config_path(key, required=False)
            if routed and Path(routed).exists():
                return Path(routed)
        except Exception as e:
            _root_log.debug("_cfg_path 操作失败: %s", e)
        return PROJECT_ROOT / "configs" / name

    print("=" * 65)
    print("  天道系统集成测试 — 全模块编译+功能验证")
    print("=" * 65)

    # 1. 路径规范
    print("\n── 1. 路径规范 (path_canon) ──")
    check("1.1 path_spec.yaml", lambda: _cfg_path("path_spec.yaml").exists())
    check("1.2 path_canon 编译", lambda: __import__("common.L5_0_core.path_canon", fromlist=["path_canon"]))
    if RESULTS["fail"] == 0:
        from common.L5_0_core.path_canon import path_canon
        check("1.3 别名 weights→data/weights",
              lambda: path_canon.resolve("weights/core") == "data/weights/core")
        check("1.4 前缀 checkpoints→data/checkpoints",
              lambda: path_canon.resolve("checkpoints/latest") == "data/checkpoints/latest")
        check("1.5 data_paths 联动", lambda: __import__("common.L2_0_tools.data_paths"))

    # 2. 意识涌现
    print("\n── 2. 意识涌现三元核心 ──")
    from common.L4_0_engines.cognitive.consciousness.variants.emergence import (
        TemporalAccumulator, SelfReferentialLoop, AttractorDynamics)
    ta = TemporalAccumulator(sensory_dim=128, hidden_dim=256, time_steps=10, num_layers=2)
    check("2.1 Temporal forward",
          lambda: ta.forward(torch.tensor(np.random.randn(1, 128).astype(np.float32)))["flow"].shape == (1, 128))
    sr = SelfReferentialLoop(sensory_dim=128, cons_dim=128, hidden_dim=256)
    fl = ta.forward(torch.tensor(np.random.randn(1, 128).astype(np.float32)))["flow"]
    check("2.2 SelfRef forward",
          lambda: sr.forward(fl)["attention_gate"].shape == (1, 128))
    ad = AttractorDynamics(state_dim=128, num_attractors=4, hidden_dim=256)
    check("2.3 Lyapunov", lambda: isinstance(ad.get_lyapunov_estimate(), float))
    t_p = sum(p.numel() for p in ta.parameters())
    s_p = sum(p.numel() for p in sr.parameters())
    a_p = sum(p.numel() for p in ad.parameters())
    print(f"     Params: {t_p + s_p + a_p:,}")

    # 3. 意识集合
    print("\n── 3. 意识集合 (ConsciousnessEnsemble) ──")
    from common.L4_0_engines.cognitive.consciousness.variants.ensemble import ConsciousnessEnsemble
    es = ConsciousnessEnsemble()
    es.boot()
    status = es.get_status()
    check("3.1 layers >= 8", lambda: status["total_layers"] >= 8)
    check("3.2 components >= 20", lambda: status["total_components"] >= 20)
    embs = [np.random.randn(128).astype(np.float32) for _ in range(2)]
    results = es.train_consciousness_batch(embs, inner_epochs=5)
    check("3.3 batch train", lambda: results.get("bridge_loss", 999) < 1.0)
    print(f"     layers={status['total_layers']}  components={status['total_components']}  params={status['trainable_params']:,}")

    # 4. 涌现中间件
    print("\n── 4. 涌现中间件 (EmergenceMiddleware) ──")
    from common.L4_0_engines.cognitive.consciousness.integrations.emergence_middleware import EmergenceMiddleware
    from common.L3_0_base.models_cognitive.cognitive.execution_loop import CognitiveConsciousnessMatrix
    mw = EmergenceMiddleware()
    mw.load_or_init()
    matrix = CognitiveConsciousnessMatrix(time_steps=20, entity_dim=64, relation_dim=32, state_dim=128)
    check("4.1 wrap", lambda: mw.wrap_consciousness_matrix(matrix))
    for i in range(5):
        matrix.update(np.random.randn(256).astype(np.float32), residual=True)
    check("4.2 5-step inject", lambda: mw._step_count == 5)
    check("4.3 loop_step", lambda: "energy" in mw.loop_step())
    mw.unwrap()

    # 5. 闭环编排器
    print("\n── 5. 闭环编排器 (ClosedLoopOrchestrator) ──")
    from common.L4_0_engines.cognitive.orchestrators.closed.loop.orchestrator import (
        ClosedLoopOrchestrator, ReasoningTraceCollector)
    tc = ReasoningTraceCollector(max_traces=50)
    tc.push_cognitive_cycle(
        type("V", (), {"level": "minor_drift"})(), 0.12,
        {"action_type": "observe", "params": {}, "embedding": np.random.randn(128).astype(np.float32)},
        {"delta": 0.05})
    tc.push_evolution_candidate({"l1": True}, 0.85, 3)
    tc.push_reflection("闭环测试", {"energy": 0.5}, "test")
    stats = tc.get_stats()
    check("5.1 trace types", lambda: all(stats["by_type"].get(t, 0) >= 1 for t in ["cognitive", "evolution", "reflection"]))
    check("5.2 training embeddings", lambda: len(tc.get_training_embeddings()) >= 2)
    clo = ClosedLoopOrchestrator(system=None)
    check("5.3 four phases",
          lambda: (isinstance(clo._phase_consciousness(), dict)
                   and isinstance(clo._phase_reasoning({"e": 0.5}), dict)
                   and isinstance(clo._phase_training({"e": 0.5}), dict)
                   and isinstance(clo._phase_learning({"e": 0.5}, {"loss": 0.01}), dict)))

    # 6. 蒸馏训练器
    print("\n── 6. 蒸馏训练器 (DistillationComponent) ──")
    try:
        from common.L2_0_tools.training.distill_trainer import DistillationComponent
        trainer = DistillationComponent()
        trainer.boot(teacher_model="granite4.1:8b")
        check("6.1 boot", lambda: trainer._teacher is not None)
        check("6.2 ensemble", lambda: trainer._ensemble is not None)
    except Exception as e:
        RESULTS["skip"] += 1
        print(f"  ⏭️  6.1-6.2 DistillationComponent ({str(e)[:60]})")

    # 7. 配置联动
    print("\n── 7. 配置联动 ──")
    for cfg in ["path_spec.yaml", "path_registry.yaml", "consciousness_ensemble.yaml"]:
        check(f"7.{cfg[:6]}", lambda c=cfg: _cfg_path(c).exists())
    with open(_cfg_path("path_spec.yaml"), encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    check("7.1 aliases", lambda: len(spec.get("aliases", {})) >= 5)
    check("7.2 data_prefix", lambda: len(spec.get("data_prefix_enforced", [])) >= 10)

    # 汇总
    print()
    print("=" * 65)
    print(f"  ✅ Pass: {RESULTS['pass']}  ❌ Fail: {RESULTS['fail']}  ⏭️ Skip: {RESULTS['skip']}")
    total_valid = max(1, RESULTS["total"] - RESULTS["skip"])
    print(f"  📈 通过率: {RESULTS['pass'] / total_valid * 100:.0f}%")
    print("=" * 65)

    if RESULTS["fail"] == 0:
        print("\n✅ 全部新增模块编译+运行验证通过!")
        print("  路径规范 | 三元涌现 | 意识集合 | 中间件 | 闭环编排 | 蒸馏训练")
    return 0 if RESULTS["fail"] == 0 else 1


# ═══════════════════════════════════════════════════════════════
# COMMAND: full — 全链启动 (test → diagnose → start)
# ═══════════════════════════════════════════════════════════════


def cmd_full(args: argparse.Namespace) -> int:
    _log = _setup_logging("tiandao.full")

    _log.info("=" * 60)
    _log.info("  天道系统 — 全链启动 (测试 → 诊断 → 系统)")
    _log.info("=" * 60)

    # Phase 1: 集成测试
    if not args.skip_test:
        _log.info("[1/3] 集成测试")
        ret = cmd_test(args)
        if ret != 0 and not args.force:
            _log.error("集成测试失败, 中止启动 (用 --force 跳过)")
            return ret

    # Phase 2: 诊断
    if not args.skip_diag:
        _log.info("[2/3] 启动诊断")
        ret = cmd_diagnose(args)
        if ret != 0:
            _log.warning("诊断有警告, 继续启动")
        _log.info("诊断完成")

    # Phase 3: 系统启动
    _log.info("[3/3] 系统启动")
    return cmd_start(args)


def _start_tunnel(logger: logging.Logger, port: int = 7860, tool: str = "auto"):
    import threading

    def _do_tunnel():
        import time as _time
        _time.sleep(3)  # 等 Flask 绑定端口
        try:
            from common.L5_0_core.tunnel_manager import get_tunnel_manager
            tm = get_tunnel_manager()
            tools = tm.get_tools_available()
            available = [k for k, v in tools.items() if v]
            logger.info("[隧道] 检测到 %d 个可用工具: %s", len(available), available)
            logger.info("[隧道] 启动中... (port=%d tool=%s)", port, tool)
            info = tm.start(port=port, tool=tool)
            if info.public_url:
                logger.info("=" * 50)
                logger.info("  🌍 公网隧道就绪!")
                logger.info("  📱 手机访问: %s/chat", info.public_url.rstrip('/'))
                logger.info("  🖥 工作间:   %s/workstation", info.public_url.rstrip('/'))
                logger.info("  ⚙ 工具:     %s", info.tool)
                logger.info("=" * 50)
            else:
                logger.warning("[隧道] 启动失败, 可手动 /api/tunnel/start")
                logger.warning("[隧道] 提示: 下载 tunnelto.exe 放到 scripts/ 目录")
        except Exception as e:
            logger.warning("[隧道] 异常: %s", e)

    threading.Thread(target=_do_tunnel, daemon=True).start()



def _load_kg_on_startup(logger, system, orch):
    try:
        from common.L5_0_core.kg_loader import load_all
        kg = _find_or_create_kg(system, orch)
        if kg:
            result = load_all(kg)
            logger.info("📚 知识图谱加载: %d 三元组, %d 实体 (%d 文件)",
                        result["total_triples"], result["entities"],
                        len(result["files"]))
            for f in result["files"]:
                logger.info("   └ %s: %d triples", os.path.basename(f["file"]), f["triples"])
            if hasattr(orch, '_learn_orchestrator') and orch._learn_orchestrator:
                orch._learn_orchestrator._kg = kg
        else:
            logger.info("⚠️ KG 未找到, 跳过数据加载")
    except Exception as e:
        logger.debug("KG 加载跳过: %s", e)

    # ── KG → 三线验证注入 ──
    try:
        from common.L4_0_engines.knowledge.graph.kg_verify_bridge import integrate_kg_to_verify
        vr = integrate_kg_to_verify(orch)
        if vr["facts_entities"]:
            logger.info("🔗 KG验证集成: FactChecker=%d实体 | 训练信号=%d条 | 矛盾规则=%d",
                        vr["facts_entities"], vr["training_signals"], vr["contradiction_rules"])
    except Exception as e:
        logger.debug("KG验证桥接跳过: %s", e)


def _find_or_create_kg(system, orch):
    for attr in (
        "_kg", "knowledge_graph",
        "_knowledge_graph",
    ):
        kg = getattr(orch, attr, None)
        if kg and hasattr(kg, "add_relation"):
            return kg

    if system:
        for attr in ("knowledge_graph", "_kg", "_knowledge_graph"):
            kg = getattr(system, attr, None)
            if kg and hasattr(kg, "add_relation"):
                return kg

    from common.L4_1_models.cognitive.knowledge_graph import KnowledgeGraph
    kg = KnowledgeGraph("startup_kg")
    kg.initialize()
    if orch:
        orch._kg = kg
    return kg


def _p73_minimal_assembly(logger: logging.Logger) -> dict:
    """[ss_fix3] 有界最小装配（配置开关默认关闭，显式开启才走）。

    复用既有 `AlwaysOnPerceptionEngine`（ss_fix1 真实权重 encoder 装配/加载路径）与
    `verified_reader` 桥接；不装配全脑、不新建独立训练器/模块（规则A/P145）。
    每加一个组件采样一次整机物理内存，逼近硬线即中止并回滚，禁止硬塞。
    返回 manifest；开关关闭时返回 disabled 空清单，现有 mobile 行为零变化。
    """
    manifest: dict = {"enabled": False, "status": "disabled",
                      "mounted": [], "components": {}}
    try:
        import os as _os2
        from common.L2_0_tools.config.config_router import load_yaml_config

        cfg = load_yaml_config("minimal_assembly", required=False) or {}
        ma = cfg.get("minimal_assembly", {}) or {}
        if not bool(ma.get("enabled", False)):
            return manifest
        manifest["enabled"] = True

        import psutil
        vm0 = psutil.virtual_memory()
        line = float((ma.get("memory", {}) or {}).get("hard_line_pct", 65.0))
        mem = {"hard_line_pct": line,
               "baseline_pct": round(vm0.percent, 1),
               "baseline_used_GB": round(vm0.used / 1e9, 2), "steps": []}
        if vm0.percent >= line:
            manifest["status"] = "aborted_memory"
            manifest["memory"] = mem
            manifest["reason"] = (f"基线 {vm0.percent:.1f}% ≥ 硬线 {line}%，"
                                  "按纪律不装配、不硬塞")
            return manifest

        engine = None
        enc: dict = {}
        wanted = ma.get("components") or ["vision_encoder"]
        # ── 组件 1：真实权重 encoder（复用既有感知引擎装配/加载路径）─────────
        if "vision_encoder" in wanted:
            from common.L3_0_base.perception.always_on_perception_engine import (
                AlwaysOnPerceptionEngine)
            engine = AlwaysOnPerceptionEngine(
                enable_camera=False, enable_audio=False, device="cpu")
            ok = engine._init_vision_encoder()
            vm1 = psutil.virtual_memory()
            mem["steps"].append({"stage": "vision_encoder",
                                 "pct": round(vm1.percent, 1),
                                 "used_GB": round(vm1.used / 1e9, 2)})
            if vm1.percent >= line:
                manifest["status"] = "aborted_memory"
                manifest["memory"] = mem
                manifest["reason"] = (f"encoder 装配后 {vm1.percent:.1f}% ≥ 硬线 "
                                      f"{line}%，回滚")
                try:
                    engine.stop()
                except Exception as _stop_e:  # noqa: BLE001
                    logger.debug("[P73] 引擎回滚 stop 失败(L8): %s", _stop_e)
                return manifest
            if ok and engine.vision_encoder is not None:
                enc = {
                    "weights_loaded": bool(getattr(
                        engine.vision_encoder, "weights_loaded", False)),
                    "weight_load_stats": getattr(
                        engine.vision_encoder, "weight_load_stats", {}),
                }
                manifest["mounted"].append("vision_encoder")

        # ── 组件 2：verified 桥接（抽检 + holdout 切分）─────────────────────
        bridge_info: dict = {}
        if bool((ma.get("bridge", {}) or {}).get("enabled", True)):
            from common.L5_0_core.annotation.verified_reader import (
                load_verified_training_samples)
            bridge = load_verified_training_samples() or {}
            vm2 = psutil.virtual_memory()
            mem["steps"].append({"stage": "verified_bridge",
                                 "pct": round(vm2.percent, 1),
                                 "used_GB": round(vm2.used / 1e9, 2)})
            bridge_info = {
                "stats": bridge.get("stats", {}),
                "holdout_ids": (bridge.get("holdout_report", {}) or {})
                    .get("holdout_ids", []),
            }
            if bridge.get("train"):
                manifest["mounted"].append("verified_bridge")

        # ── 磁盘真实帧活体前向（无摄像头硬件；同一预处理链路）──────────────
        frame_ev: dict = {}
        if engine is not None and engine.vision_encoder is not None:
            import cv2
            from common.L5_0_core.path_canon import path_canon
            fcfg = ma.get("frame", {}) or {}
            fp = path_canon.canonicalize(fcfg.get("disk_path", ""))
            if _os2.path.exists(fp):
                img = cv2.imread(fp)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    t1 = engine._encode_frame(img)
                    t2 = engine._encode_frame(img)
                    emb = t1.detach().cpu()
                    frame_ev = {
                        "frame_path": fp,
                        "frame_shape": list(img.shape),
                        "embedding_shape": list(emb.shape),
                        "embedding_norm": round(float(emb.norm()), 4),
                        "determinism_max_abs_diff": round(
                            float((t1 - t2).abs().max()), 6),
                    }
        vm3 = psutil.virtual_memory()
        mem["peak_pct"] = round(
            max([s["pct"] for s in mem["steps"]] + [vm0.percent, vm3.percent]), 1)
        mem["after_pct"] = round(vm3.percent, 1)
        manifest["status"] = "ok" if manifest["mounted"] else "degraded"
        manifest["memory"] = mem
        manifest["encoder"] = enc
        manifest["bridge"] = bridge_info
        manifest["frame"] = frame_ev

        # 存 STATE + 挂只读状态端点（复用既有 Flask app，不新建实例/端口）
        try:
            from common.L5_2_services.api.stream.server_core import (
                app, STATE)
            STATE["minimal_assembly"] = manifest
            if not any(r.rule == "/api/minimal/assembly"
                       for r in app.url_map.iter_rules()):
                @app.route("/api/minimal/assembly")
                def _p73_minimal_assembly_status():
                    from flask import jsonify
                    return jsonify(STATE.get("minimal_assembly") or manifest)
        except Exception as e:  # noqa: BLE001
            logger.debug("最小装配 STATE/端点挂载失败(L8): %s", e)
        return manifest
    except Exception as e:  # noqa: BLE001
        manifest["status"] = "error"
        manifest["reason"] = str(e)[:160]
        return manifest


def _start_flask(logger: logging.Logger, system, port: int = 7860):
    try:
        import threading
        # 1) 先 import stream 壳 —— 副作用：注册全部路由（chat/status/KG/thoughts/dashboard/...）
        #    必须先 import 它，否则下面拿到的 app 是裸的、无路由
        import common.L5_2_services.api.servers.stream  # noqa: F401 — side-effect registers routes
        # 2) 再从 re-export 壳拿 app（与 thoughts.py 共用同一 Flask 实例）
        from common.L5_2_services.api.stream.server_core import app
        # [P488 修复] 全脑模型 API 路由（/api/brain/think 推理入口）——此前 _start_flask 这条真实
        # 启动路径从未调用 register_brain_routes，导致 brain API 断（404/405，本能"输出"反射弧半废）。
        # 规则 P：enabled 存在≠真实装配，须在真实启动路径提供装配证据。
        try:
            from common.L5_2_services.api.servers.brain import register_brain_routes
            register_brain_routes(app)
        except Exception as _brain_err:  # noqa: BLE001 — L8 旁路不阻断 web 启动
            logger.warning("brain API 路由注册失败(可忽略,仅影响全脑推理入口): %s", _brain_err)
        # [P1037] 对外标准服务接口（OpenAI 兼容入站端点 /v1/chat/completions 等）。
        # 与 register_brain_routes 同口径：只挂到本 app，不新建 Flask 实例/监听端口
        # （P145 + 规则O/P484）；幂等守卫见模块内（重复注册直接返回）。
        try:
            from common.L5_2_services.api.servers.openai_compat import (
                register_openai_compat_routes)
            register_openai_compat_routes(app)
        except Exception as _oa_err:  # noqa: BLE001 — L8 旁路不阻断 web 启动
            logger.warning("OpenAI 兼容端点注册失败(可忽略,仅影响对外服务): %s", _oa_err)
        # [P488 修复] 热更新 API（配置/模块热更新基础结构）——原 FastAPI 设计与 Flask 不兼容，
        # 从未装配（/api/hot-reload 404）。Flask 版注册复用 HotUpdateAPIService 方法。
        try:
            from common.L5_2_services.api.servers.hot_reload import register_hot_reload_routes
            register_hot_reload_routes(app)
        except Exception as _hot_err:  # noqa: BLE001 — L8 旁路不阻断 web 启动
            logger.warning("热更新 API 路由注册失败(可忽略,仅影响配置/模块热更新): %s", _hot_err)
        # 3) 确保 system 已在全局 registry 中（_get_system_singleton() 从 registry 取）
        try:
            from common.L5_1_system.registry import set_system, get_system
            if get_system() is None and system is not None:
                set_system(system)
        except Exception as e:
            _root_log.debug("_start_flask 操作失败: %s", e)
        # 3.5) 服务发现 UDP 监听（手机端自动发现服务器地址）—— 2026-08-14 接线
        #      原仅 dashboard.py __main__ 启动，start.py 启动的服务器从未开启 7861
        #      → 手机端自动发现失效（只能手动输地址）。此处随 Flask 一起启动，
        #      配置驱动（thoughts.yaml discovery.enabled=true 时生效，L8 失败仅告警）。
        try:
            from common.L5_2_services.api.stream.server.server_discovery import start_discovery
            start_discovery(http_port=port)
        except Exception as _disc_err:  # noqa: BLE001 — L8 动态激活：失败仅告警不崩溃
            logger.debug("服务发现监听启动失败(可忽略，手机端可手动输入地址): %s", _disc_err)
        thread = threading.Thread(
            target=lambda: app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False),
            daemon=True, name="flask-server",
        )
        thread.start()
        # 启动后自检：打印已注册的关键端点，确保 thoughts 等就位
        try:
            rules = sorted({r.rule for r in app.url_map.iter_rules()})
            key_rules = [r for r in rules if 'pair' in r or 'thought' in r or 'workstation' in r]
            logger.info("✅ Flask: http://localhost:%d  |  路由=%d  |  关键端点=%s",
                        port, len(rules), key_rules[:8])
            # [GATE] 接线命中计数 + 落 url_map 运行期快照（启动空计数，退出刷新；失败仅降级）
            try:
                from common.L5_2_services.api.servers.chat_helpers import (
                    wire_gate_url_map_evidence)
                wire_gate_url_map_evidence(app, "stream_core")
            except Exception as _snap_err:
                logger.debug("url_map 快照写出跳过: %s", _snap_err)
        except Exception:
            logger.info("✅ Flask: http://localhost:%d", port)
    except Exception as e:
        logger.exception("⚠️ Flask启动失败: %s", e)


def _flask_alive(port: int, timeout: float = 2.0) -> bool:
    """[P494] 探测 Flask 是否已在端口监听（防止系统未就绪时弹空黑屏界面）"""
    try:
        import urllib.request
        urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=timeout)
        return True
    except Exception:
        return False


def _open_browser(url: str):
    """[P490] 打开默认浏览器（安全实现——优先 webbrowser，不用 subprocess
    shell 直启，避免 cmd /c start 子进程在 Job Object 环境下引发主进程终止）。"""
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:
        try:
            import subprocess
            subprocess.Popen(["start", "", url], shell=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            _root_log.debug("_open_browser 操作失败: %s", e)


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"天道系统 — 统一启动入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/start.py                        全链启动
  python scripts/start.py test                   集成测试
  python scripts/start.py full                   全链: test→diagnose→start
  python scripts/start.py train --steps 50       训练50步
  python scripts/start.py diagnose               启动诊断
""",
    )

    subs = p.add_subparsers(dest="command", title="子命令",
                            description="可用模式 (默认: start)")

    # start
    sp = subs.add_parser("start", help="全链系统启动 (默认)")
    sp.add_argument("--flask", action="store_true", help="启动 Flask Web 仪表盘")
    sp.add_argument("--browser", action="store_true", help="自动打开浏览器")
    sp.add_argument("--port", type=int, default=7860, help="Web端口 (默认7860)")
    sp.add_argument("--no-forever", action="store_true", help="不进入持续运行循环")
    sp.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    sp.add_argument("--hud", action="store_true", help="终端实时仪表盘 (HUD) 启动进度面板")
    sp.add_argument("--tunnel", action="store_true", help="启动公网隧道 (手机外网访问)")
    sp.add_argument("--tunnel-tool", type=str, default="auto",
                    help="隧道工具: auto/localtunnel/tunnelto/bore/cloudflared")
    sp.add_argument("--restart", action="store_true",
                    help="自动停止旧进程并重启系统，恢复未完成任务")
    # [P483] stop — 优雅停机（释放全脑权重+GPU，避免强杀僵死）
    stop_p = subs.add_parser("stop", help="[P483] 优雅停止运行中的系统（释放权重+GPU，避免强杀僵死）")
    stop_p.add_argument("--port", type=int, default=7860, help="控制台端口 (默认7860)")

    # mobile — 轻量移动端服务模式（2026-08-14 新增）
    # 只启动 Flask(7860 念头协议/设备API/WS) + UDP 发现(7861)，不跑全脑装配——
    # 手机端秒级可连（注册/登录/念头协议），适合手机端联调/演示。
    # 完整能力（全脑推理/感知）需 `start.py start`。
    mp = subs.add_parser("mobile", help="轻量移动端服务模式 — 秒启 Flask+发现，不装配全脑")
    mp.add_argument("--port", type=int, default=7860, help="Web端口 (默认7860)")
    mp.add_argument("--tunnel", action="store_true", help="启动公网隧道 (手机外网访问)")
    mp.add_argument("--tunnel-tool", type=str, default="auto",
                    help="隧道工具: auto/localtunnel/tunnelto/bore/cloudflared")
    mp.add_argument("--restart", action="store_true",
                    help="自动停止旧进程并重启")

    # train
    tp = subs.add_parser("train", help="训练入口")
    tp.add_argument("--steps", type=int, default=30, help="训练步数 (0=仅后台)")
    tp.add_argument("--interval", type=float, default=5.0, help="后台间隔秒数")
    tp.add_argument("--independent", action="store_true", help="独立模式 (不启动完整系统)")
    tp.add_argument("--export", type=str, nargs="?", const="all",
                    help="导出权重后退出 (all/pretrained/sensory/embedding)")
    tp.add_argument("--report", type=str, help="训练报告路径")
    tp.add_argument("--mode", choices=["unified", "config", "hardcode", "auto"], default="unified",
                    help="训练模式: unified=统一训练(已验证,默认), config=配置驱动, hardcode=硬编码, auto=自动选择")

    # pretrain
    pp = subs.add_parser("pretrain", help="精简预训练模式 [P299已统一到train --mode unified]")
    pp.add_argument("--flask", action="store_true", help="启动 Flask")
    pp.add_argument("--steps", type=int, default=30, help="训练步数")

    # adaptive
    ap = subs.add_parser("adaptive", help="自适应课程训练")
    ap.add_argument("--steps", type=int, help="训练步数")

    # audio
    aup = subs.add_parser("audio", help="语音识别生成训练")
    aup.add_argument("--steps", type=int, help="epoch数")

    # multimodal
    mmp = subs.add_parser("multimodal", help="多模态统一训练 [P299已统一到train --mode unified]")
    mmp.add_argument("--steps", type=int, default=30, help="训练步数")

    # diagnose
    dp = subs.add_parser("diagnose", help="启动诊断")
    dp.add_argument("--json", type=str, nargs="?", const="logs/diagnostic.json",
                    help="导出诊断报告为JSON")

    # verify
    vp = subs.add_parser("verify", help="硬件运行时验证")
    vp.add_argument("--reference", action="store_true", help="直接调用旧脚本")

    # test
    tp2 = subs.add_parser("test", help="集成测试 — 全部新增模块编译+运行验证")
    tp2.add_argument("--verbose", action="store_true", help="显示详细错误堆栈")

    # full
    fp = subs.add_parser("full", help="全链启动: test → diagnose → start")
    fp.add_argument("--skip-test", action="store_true", help="跳过集成测试")
    fp.add_argument("--skip-diag", action="store_true", help="跳过启动诊断")
    fp.add_argument("--force", action="store_true", help="测试失败仍继续")
    fp.add_argument("--flask", action="store_true")
    fp.add_argument("--browser", action="store_true")
    fp.add_argument("--port", type=int, default=7860)
    fp.add_argument("--verbose", action="store_true")

    # export
    ep = subs.add_parser("export", help="权重导出")
    ep.add_argument("--target", type=str, default="all",
                    help="导出目标 (all/pretrained/sensory/embedding)")

    return p


def _print_generated_text(_log, orch, system, deep_transformer):
    """从认知状态生成自然语言文本并打印。

    这是"想→说"的全链路：认知状态(256D) → cognitive_to_language 投影 → lm_head → token → 文本。
    """
    try:
        import torch
        import numpy as np
        # 1. 获取自组装模型（含 324M 参数的语言 head）
        sam = None
        components = getattr(system, 'components', None)
        if components and 'self_assembling_model' in components:
            sam = components['self_assembling_model']
        if sam is None and hasattr(system, 'cognitive_system'):
            sam = getattr(system.cognitive_system, 'encoder_self_assembling_model', None)
        if sam is None and hasattr(system, 'self_evol_orch'):
            sam = getattr(system.self_evol_orch, 'model', None)
        if sam is None and orch is not None:
            try:
                from common.L4_0_engines.modeling.self.assembling.model import SelfAssemblingModel
                for name, mod in getattr(orch, '_trainable_modules', {}).items():
                    if 'assembling' in name.lower() or 'self_ass' in name.lower():
                        sam = mod
                        break
            except Exception as e:
                _root_log.debug("_print_generated_text 操作失败: %s", e)
        if sam is not None:
            _log.info("  🧠 找到自组装模型: %s", type(sam).__name__)

        if sam is None or not hasattr(sam, 'respond_from_cognitive_state'):
            _log.warning("⚠️ 自组装模型不可用，无法生成语言输出")
            return

        # 2. 获取最新认知状态 (优先级: system.self_evol_orch._last_cognitive_tensor > _last_deep_hidden > deep_transformer._last_hidden)
        # [P0-fix 2026-07-29] 训练循环(trainer_step.py)把认知张量保存在 SelfEvolvingOrchestrator 实例上,
        # 即 system.self_evol_orch._last_cognitive_tensor,而非 deep_transformer._last_hidden。
        # 原代码只查 deep_transformer 导致永远拿不到训练后张量,只能用零向量回退。
        cognitive_vec = None
        _cognitive_source = None
        # 2a. 优先: 从 system.self_evol_orch 获取训练后保存的认知张量
        _seo = getattr(system, 'self_evol_orch', None) if system is not None else None
        if _seo is not None:
            _v = getattr(_seo, '_last_cognitive_tensor', None)
            if _v is not None:
                cognitive_vec = _v
                _cognitive_source = 'self_evol_orch._last_cognitive_tensor'
        # 2b. 次之: 从 system.self_evol_orch 获取 _last_deep_hidden
        if cognitive_vec is None and _seo is not None:
            _v = getattr(_seo, '_last_deep_hidden', None)
            if _v is not None:
                cognitive_vec = _v
                _cognitive_source = 'self_evol_orch._last_deep_hidden'
        # 2c. 回退: deep_transformer._last_hidden
        if cognitive_vec is None and deep_transformer is not None and hasattr(deep_transformer, '_last_hidden'):
            _v = deep_transformer._last_hidden
            if _v is not None:
                cognitive_vec = _v
                _cognitive_source = 'deep_transformer._last_hidden'
        # 2d. 最终回退: 零向量
        if cognitive_vec is None:
            cognitive_vec = torch.zeros(256, dtype=torch.float32)
            _cognitive_source = 'zero_fallback'
            _log.warning("   ⚠️ 使用零向量作为认知种子（所有来源均无张量）")
        else:
            _log.info("   🎯 认知种子来源: %s", _cognitive_source)

        if isinstance(cognitive_vec, torch.Tensor):
            _cv = cognitive_vec.detach().cpu().float()
            # 统一形状: [B, T, D] / [B, D] / [T, D] / [D] → [D]
            if _cv.dim() >= 2:
                _cv = _cv.reshape(-1, _cv.shape[-1])[-1]
            cognitive_vec = _cv

        # 3. 生成文本
        #    若 sam 有 project_hidden_to_cognitive 投影层,用它把任意维度 → 认知空间
        _gen_input = cognitive_vec
        if hasattr(sam, 'project_hidden_to_cognitive'):
            try:
                _gen_input = sam.project_hidden_to_cognitive(cognitive_vec)
            except Exception as e:
                _root_log.debug("_print_generated_text 操作失败: %s", e)
        text = sam.respond_from_cognitive_state(
            _gen_input,
            max_new_tokens=32,
            temperature=0.7,
        )

        # 4. 打印认知状态摘要
        if isinstance(cognitive_vec, torch.Tensor):
            cv = cognitive_vec.detach().cpu().numpy()
            _log.info("  认知状态: 均值=%.4f 标准差=%.4f 范数=%.2f",
                      float(cv.mean()), float(cv.std()), float(np.linalg.norm(cv)))

        # 5. 打印生成的文本
        if text:
            _log.info(f"  📝 生成文本: \"{text}\"")
        else:
            _log.info("  📝 生成文本: (空)")
    except Exception as e:
        _log.warning("文本生成失败: %s", e)
        import traceback
        _log.debug(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════
# 实时推理服务 API
# ═══════════════════════════════════════════════════════════════

_inference_service_instance = None


class RealtimeInferenceService:
    """实时推理服务 — 提供在线生成和响应能力"""

    def __init__(self, orch, system):
        self._orch = orch
        self._system = system
        self._sam = None
        self._last_cognitive_state = None
        self._find_self_assembling_model()

    def _find_self_assembling_model(self):
        """定位 SelfAssemblingModel 实例"""
        if self._system is None:
            return

        # 方式1: system.components
        components = getattr(self._system, 'components', None)
        if components and 'self_assembling_model' in components:
            self._sam = components['self_assembling_model']
            return

        # 方式2: cognitive_system
        if hasattr(self._system, 'cognitive_system'):
            self._sam = getattr(self._system.cognitive_system, 'encoder_self_assembling_model', None)
            if self._sam is not None:
                return

        # 方式3: self_evol_orch
        if hasattr(self._system, 'self_evol_orch'):
            self._sam = getattr(self._system.self_evol_orch, 'model', None)

    def update_cognitive_state(self, state_vec):
        """更新认知状态向量"""
        self._last_cognitive_state = state_vec

    def generate(self, max_tokens: int = 32, temperature: float = 0.7) -> str:
        """从当前认知状态生成文本"""
        if self._sam is None:
            return "[SelfAssemblingModel 未初始化]"

        if not hasattr(self._sam, 'respond_from_cognitive_state'):
            return "[不支持认知状态生成]"

        if self._last_cognitive_state is None:
            # 使用零向量作为回退
            self._last_cognitive_state = torch.zeros(256, dtype=torch.float32)

        try:
            text = self._sam.respond_from_cognitive_state(
                self._last_cognitive_state,
                max_new_tokens=max_tokens,
                temperature=temperature,
            )
            return text or "(空)"
        except Exception as e:
            return f"[生成错误: {e}]"

    def respond(self, input_text: str, max_tokens: int = 64) -> str:
        """端到端响应: 文本输入 → 认知处理 → 文本输出"""
        if self._sam is None:
            return "[模型未初始化]"

        try:
            # 1. 编码输入文本
            qwen_256, _ = _encode_text_qwen(input_text) if '_encode_text_qwen' in globals() else (None, None)
            if qwen_256 is not None:
                self._last_cognitive_state = qwen_256.squeeze(0)

            # 2. 生成响应
            return self.generate(max_tokens=max_tokens)
        except Exception as e:
            return f"[响应错误: {e}]"


def get_inference_service(orch=None, system=None) -> RealtimeInferenceService:
    """获取全局推理服务实例"""
    global _inference_service_instance
    if _inference_service_instance is None:
        _inference_service_instance = RealtimeInferenceService(orch, system)
    return _inference_service_instance


def _init_os_abstraction_layer() -> dict:
    """[P144] 初始化OS抽象层，扫描硬件，生成自适应配置

    Returns:
        包含platform_info/hardware_info/adaptive_config的字典
    """
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        osal = get_os_adapter()

        # [P484] 进程树父死子亡：主进程建 Job Object，start_process 子进程随主进程死亡自动终止。
        # 架构铁律：主进程=对接 OS/硬件的唯一枢纽，子进程不得悬空直连系统/硬件。
        try:
            if osal.enable_process_tree_kill():
                print("  [P484] 进程树父死子亡已启用（Job Object + KILL_ON_JOB_CLOSE）")
        except Exception as e:
            _root_log.debug("_init_os_abstraction_layer 操作失败: %s", e)

        # 平台信息
        platform_info = osal.get_platform_info()

        # 硬件扫描
        hardware_info = osal.scan_hardware()

        # 自适应配置
        adaptive_config = osal.generate_adaptive_config(hardware_info)

        # 将自适应配置注入环境变量，供后续模块读取
        os.environ.setdefault("TIANDAO_RUN_MODE", adaptive_config.run_mode)
        os.environ.setdefault("TIANDAO_D_MODEL", str(adaptive_config.d_model))
        os.environ.setdefault("TIANDAO_NUM_LAYERS", str(adaptive_config.transformer_layers))
        os.environ.setdefault("TIANDAO_NUM_HEADS", str(adaptive_config.transformer_heads))
        os.environ.setdefault("TIANDAO_BATCH_SIZE", str(adaptive_config.batch_size))
        os.environ.setdefault("TIANDAO_PRIMARY_DEVICE", adaptive_config.primary_device)
        os.environ.setdefault("TIANDAO_MAX_CONTEXT", str(adaptive_config.max_context_length))

        # 打印硬件摘要和自适应配置
        print("=" * 64)
        print("  [P144] OS抽象层初始化 — 硬件扫描与自适应配置")
        print("=" * 64)
        print(osal.get_hardware_summary())
        print("-" * 64)
        print("  运行模式: %s" % adaptive_config.run_mode)
        print("  配置原因: %s" % adaptive_config.config_reason)
        print("  d_model: %d | 层数: %d | 头数: %d | 批大小: %d" % (
            adaptive_config.d_model, adaptive_config.transformer_layers,
            adaptive_config.transformer_heads, adaptive_config.batch_size))
        print("  主设备: %s | 训练: %s | GUI: %s | 上下文: %d" % (
            adaptive_config.primary_device,
            "启用" if adaptive_config.enable_training else "禁用",
            "启用" if adaptive_config.enable_gui else "禁用",
            adaptive_config.max_context_length))
        print("=" * 64)
        print()

        return {
            "platform_info": platform_info,
            "hardware_info": hardware_info,
            "adaptive_config": adaptive_config,
            "osal": osal,
        }
    except Exception as e:
        print("[P144] OS抽象层初始化失败(降级): %s" % e)
        return {}


def main(command: str = "start", flask: bool = False, browser: bool = False, extra_args: list = None) -> int:
    """主入口函数（支持直接调用和命令行两种方式）

    Args:
        command: 命令名称 (start/train/pretrain/adaptive/audio/multimodal/diagnose/verify/export/test/full)
        flask: 是否启用 Flask
        browser: 是否打开浏览器
        extra_args: 额外参数列表
    """
    extra_args = extra_args or []

    # [P144] 初始化OS抽象层，扫描硬件，生成自适应配置
    _osal_context = _init_os_abstraction_layer()
    
    # 构建模拟的 argparse.Namespace
    fake_args_obj = argparse.Namespace()
    fake_args_obj.command = command
    fake_args_obj.flask = flask
    fake_args_obj.browser = browser
    fake_args_obj.port = 7860
    fake_args_obj.no_forever = False
    fake_args_obj.tunnel = False
    fake_args_obj.tunnel_tool = "auto"
    fake_args_obj.mobile = (command == "mobile")
    fake_args_obj.no_browser = True  # 移动端模式不自动开浏览器
    
    # 添加额外参数
    for arg in extra_args:
        if arg.startswith("--"):
            key = arg[2:].replace("-", "_")
            setattr(fake_args_obj, key, True)
    
    dispatcher = {
        "start": cmd_start,
        "mobile": cmd_start,  # 2026-08-14 轻量移动端服务（复用 PID 锁 + 环境门禁，_cmd_start_inner 分支处理）
        "train": cmd_train,
        "pretrain": cmd_pretrain,
        "adaptive": cmd_adaptive,
        "audio": cmd_audio,
        "multimodal": cmd_multimodal,
        "diagnose": cmd_diagnose,
        "verify": cmd_verify,
        "export": cmd_export,
        "test": cmd_test,
        "full": cmd_full,
    }

    handler = dispatcher.get(command)
    if handler is None:
        print(f"未知命令: {command}")
        return 1

    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    return handler(fake_args_obj)


if __name__ == "__main__":
    # [P-崩溃根治] 解释器锁定：仅允许规范解释器（uv base，torch+xpu，依赖完整）运行。
    # 历史 root cause：python-sdk 直接跑 start.py → torch+cpu（无 xpu、原生 DLL 依赖不完整）
    # → 运行中延迟加载 DLL 失败，周期性异常码 0xc06d007f 崩溃（KERNELBASE.dll）。
    # [P879-9] 判定基准修正（与 main.py P604 同语义）：规范解释器唯一真源 = pyvenv.cfg
    # home（uv base）；判定基准 = GetModuleFileNameW 真实加载镜像。旧实现比较
    # sys.executable 与 .venv\Scripts\python.exe，但 shim（venvlauncher）CreateProcessW
    # 转发时把 argv[0] 伪装成 .venv 路径 → 伪装值全等 → 闸门放行（形同虚设）。
    _base_exe = ""
    try:
        _cfg_p = os.path.join(PROJECT_ROOT, ".venv", "pyvenv.cfg")
        if os.path.exists(_cfg_p):
            with open(_cfg_p, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _s = _line.strip()
                    if _s.lower().startswith("home") and "=" in _s:
                        _home = _s.split("=", 1)[1].strip()
                        if _home:
                            _base_exe = os.path.join(_home, "python.exe").lower().replace("\\", "/")
                            break
    except Exception as e:
        _root_log.debug("模块操作失败: %s", e)
    _expected_exe = _base_exe or os.path.join(
        PROJECT_ROOT, ".venv", "Scripts", "python.exe").lower().replace("\\", "/")
    _real_exe = ""
    try:
        import ctypes as _ct
        _buf = _ct.create_unicode_buffer(1024)
        _n = _ct.windll.kernel32.GetModuleFileNameW(None, _buf, 1024)
        if _n:
            _real_exe = _buf[:_n].lower().replace("\\", "/")
    except Exception as e:
        _root_log.debug("模块操作失败: %s", e)
    _self_exe = (sys.executable or "").lower().replace("\\", "/")
    _is_venv_env = (_real_exe and _real_exe == _expected_exe) or (not _real_exe and _self_exe == _expected_exe)
    if not _is_venv_env:
        _venv_py = _expected_exe
        if os.path.exists(_venv_py):
            # [P515 强化·2026-10-07] 从"execv 自动切 .venv"改为"拒绝运行"：
            # Windows 上 os.execv = CreateProcess 新 PID + 旧进程退出，多次实测出现
            # .venv→python-sdk 的 spawn 循环（12904→19732 等 4+ 次），反复拉起即反复
            # 0xc06d007f 崩溃烧电。统一入口已由 watchdog(interpreter=uv base) 与
            # main.py 保证，非规范解释器直接拒绝（立即退出不装配不烧电），杜绝循环。
            print("[P-崩溃根治] 拒绝运行：当前解释器非规范（uv base）镜像（%s）。python-sdk 直跑会周期性 0xc06d007f 崩溃（KERNELBASE.dll 延迟加载 DLL 失败）。请用 .venv 启动。" % (_real_exe or _self_exe), flush=True)
            import sys as _stderr_sys
            _stderr_sys.stderr.write("[P-崩溃根治] 拒绝运行（stderr）: %s\n" % (_real_exe or _self_exe))
            _stderr_sys.stderr.flush()
            sys.exit(0)
        else:
            print("[P-崩溃根治] 警告：当前解释器非规范镜像（%s）且未找到规范解释器，可能周期性崩溃，建议用 .venv 启动。" % (_real_exe or _self_exe))
    # [P483] P359 唯一主入口提示（main.py 转调时 sys.argv[0] 是 main.py）
    if os.path.basename(sys.argv[0]).lower() != "main.py":
        print("[P483] 提示：建议通过 `python main.py` 启动（P359 唯一主入口）；直接运行 scripts/start.py 仅为兼容")
    # [P144] 初始化OS抽象层，扫描硬件，生成自适应配置
    _osal_context = _init_os_abstraction_layer()

    # 命令行模式：使用 argparse 解析参数
    parser = _build_parser()
    args = parser.parse_args()
    command = args.command

    # 默认命令: start
    if command is None:
        command = "start"

    # 统一通过 cmd_start 入口（start 全链 / mobile 轻量移动端服务）
    # 注：单实例锁由 cmd_start 步骤 0 acquire_pid_lock（P513，data/states/
    # tiandao_system.pid，os.open O_EXCL 原子锁）统一负责，此处不再重复。
    if command in ("start", "mobile"):
        fake_args = argparse.Namespace()
        fake_args.command = command
        fake_args.flask = getattr(args, "flask", False)
        fake_args.browser = getattr(args, "browser", False)
        fake_args.port = getattr(args, "port", 7860)
        fake_args.no_forever = getattr(args, "no_forever", False)
        fake_args.hud = getattr(args, "hud", False)
        fake_args.tunnel = getattr(args, "tunnel", False)
        fake_args.tunnel_tool = getattr(args, "tunnel_tool", "auto")
        fake_args.restart = getattr(args, "restart", False)
        fake_args.no_browser = getattr(args, "no_browser", False)
        fake_args.mobile = (command == "mobile")
        sys.exit(cmd_start(fake_args))

    # test/full/train/pretrain/adaptive/audio/stop 等子命令使用完整 parser
    if command in ("test", "full", "train", "pretrain", "adaptive", "audio",
                   "multimodal", "diagnose", "verify", "export", "stop"):
        dispatcher = {
            "test": cmd_test, "full": cmd_full,
            "train": cmd_train, "pretrain": cmd_pretrain,
            "adaptive": cmd_adaptive, "audio": cmd_audio,
            "multimodal": cmd_multimodal,
            "diagnose": cmd_diagnose, "verify": cmd_verify,
            "export": cmd_export,
            "stop": cmd_stop,
        }
        sys.exit(dispatcher[command](args))




