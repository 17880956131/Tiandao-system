# -*- coding: utf-8 -*-
"""
天道系统 — 唯一主入口（主要唯一）
====================================

[P359] 统一所有接口到 main.py，舍弃其他入口。
本文件是系统的唯一主入口，所有启动/训练/推理都从这里进。

用法：
  python main.py                    # 默认全链启动
  python main.py start              # 全链启动（同默认）
  python main.py train --steps 100  # 训练
  python main.py diagnose           # 诊断
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Intel XPU 兼容性
os.environ.setdefault("PYTORCH_ENABLE_XPU_FALLBACK", "1")

# [R1 2026-12-02] 主进程默认放行 XPU：隔离子进程 12 步 forward/backward/SGD on xpu
# 实测 loss 单调降、无 0xc06d007f/原生崩溃、整机内存峰值 61.1%（≤65% 硬线）、XPU 显存
# 峰值 0.24MB。P610/P608 补丁以 TIANDAO_MAIN_XPU_ENABLE=="1" 为放行条件，此处默认置 1。
# 回滚：外部显式 TIANDAO_MAIN_XPU_ENABLE=0（或不置 1）即重新打补丁、主进程退回 CPU。
os.environ.setdefault("TIANDAO_MAIN_XPU_ENABLE", "1")

# [P490 崩溃根治·统一入口] MKL/OMP 单线程治理必须早于 torch import——
# start.py 已注入全套，但看门狗路径直接 subprocess 起 main.py（不经过 start.py），
# 缺失 SEQUENTIAL 治理 → mkl_tbb_thread.3.dll 卸载竞态（0xc0000005）/延迟加载
# 序数错误（0xc06d007f）复现（2026-10-06 20:45 实测崩溃于 mkl_tbb_thread.3.dll_unloaded）。
# 全套强制单线程：无线程池即无卸载竞态，CPU 预处理略慢但稳定优先。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("MKL_DOMAIN_NUM_THREADS", "MKL_BLAS=1")
os.environ.setdefault("TIANDAO_FORCE_SINGLE_THREAD", "1")

# 确保项目根目录在 path 里
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# 平台分支标记：Windows venv 布局（Scripts/python.exe、Lib/site-packages、
# windll 取真实镜像）与 POSIX venv 布局（bin/python、lib/python3.x/site-packages）
# 解释器闸门与 site-packages 注入共用此标记。
_IS_WIN = sys.platform == "win32"

# [方案B 临时目录纠偏] 2026-11-10 14:49 起根目录出现 torchinductor_17880/ 与
# tiandao_audio_worker/（18 个真实录音 .npy）：TEMP/TMP 被宿主置为项目路径，
# tempfile.gettempdir() 因此解析到项目根（正常候选含 ~\AppData\Local\Temp，
# 仅"全部缺失"不会落到 cwd，故不是环境变量缺失）。此处检测并强制纠正：
#   1) 临时目录落在项目内 → 覆盖为 %LOCALAPPDATA%\Temp
#   2) TEMP 或 TMP 缺失      → 补齐
# 纠正后清 tempfile 缓存，子进程（audio worker 等）继承新值。
import tempfile as _tempfile
_TEMP_SYS = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Temp")
if os.environ.get("LOCALAPPDATA") and os.path.isdir(_TEMP_SYS):
    try:
        _temp_inside_project = (
            os.path.commonpath([os.path.abspath(_tempfile.gettempdir()), str(PROJECT_ROOT)])
            == str(PROJECT_ROOT)
        )
    except ValueError:
        _temp_inside_project = False
    if _temp_inside_project or not (os.environ.get("TEMP") and os.environ.get("TMP")):
        os.environ["TEMP"] = _TEMP_SYS
        os.environ["TMP"] = _TEMP_SYS
        _tempfile.tempdir = None

# [P184 崩溃取证] 2026-11-16 两次静默退出（PID 39896 @12:36:37、PID 29356 @15:04:39）：
# 无 Traceback、无 MemoryError、无停机记录、Windows 事件日志无 Application Error，
# 进程凭空消失。与本文件 P490 注释记录的 0xc0000005（DLL 卸载竞态）/
# 0xc06d007f（延迟加载序数错误）同构——原生崩溃不产生 Python 栈。
# 本段启用 faulthandler：捕获 SIGSEGV/SIGABRT/SIGFPE/SIGBUS 并把当前挪用的
# Python 栈追加写入 logs/faulthandler.log（逐行 flush，崩溃前不丢缓冲）。
try:
    import faulthandler as _fh
    _fh_log = PROJECT_ROOT / "logs" / "faulthandler.log"
    _fh_log.parent.mkdir(parents=True, exist_ok=True)
    _fh_stream = open(_fh_log, "a", buffering=1, encoding="utf-8")
    _fh_stream.write(f"\n===== process start pid={os.getpid()} ts={time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    _fh_stream.flush()
    _fh.enable(file=_fh_stream, all_threads=True)
except Exception:
    pass

# [P604-加固] 解释器硬闸门（P510 语义扩展到 main.py 路径）。python-sdk 等
# 非规范解释器缺 gguf/sentencepiece/openvino → 装配完成后 DLL 延迟加载
# 0xc06d007f 硬崩（2026-10-11 三次实测：3388/1572/29040，Windows 事件日志同码）。
# [P879-9] 判定基准修正：旧实现用 sys.executable 与 .venv\Scripts\python.exe 比较，
# 但 .venv 的 python.exe 是 CPython venvlauncher（shim）——CreateProcessW 转发时把
# argv[0] 伪装成 .venv 路径传给 uv base、且不注入 PYTHONEXECUTABLE，旧双条件被
# 伪装值全部放行（p604_gate.log 从不产生），闸门形同虚设。
# 修正：规范解释器唯一真源 = pyvenv.cfg home（uv base）；判定基准 = GetModuleFileNameW
# 真实加载镜像（shim 转发后=uv base，正常匹配；python-sdk 等非规范解释器被真拦截）。
try:
    _base_exe = ""
    try:
        _cfg_p = PROJECT_ROOT / ".venv" / "pyvenv.cfg"
        if _cfg_p.exists():
            for _line in _cfg_p.read_text(encoding="utf-8").splitlines():
                _s = _line.strip()
                if _s.lower().startswith("home") and "=" in _s:
                    _home = _s.split("=", 1)[1].strip()
                    if _home:
                        if _IS_WIN:
                            _base_exe = str(Path(_home) / "python.exe").lower().replace("\\", "/")
                        else:
                            # POSIX venv：base 解释器无 .exe 后缀，取当前解释器文件名
                            _base_exe = str(Path(_home) / Path(sys.executable).name).lower()
                        break
    except Exception:
        pass
    if _IS_WIN:
        _expected_exe = (_base_exe or str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")).lower().replace("\\", "/")
    else:
        _expected_exe = (_base_exe or str(PROJECT_ROOT / ".venv" / "bin" / Path(sys.executable).name)).lower()
    _real_exe = ""
    if _IS_WIN:
        try:
            import ctypes as _ct
            _buf = _ct.create_unicode_buffer(1024)
            _n = _ct.windll.kernel32.GetModuleFileNameW(None, _buf, 1024)
            if _n:
                _real_exe = _buf[:_n].lower().replace("\\", "/")
        except Exception:
            pass
    else:
        # POSIX 无 windll：以 realpath(sys.executable) 作为真实加载镜像；
        # 项目自有 venv（.venv/bin 下）视为合法解释器，不做 base/home 强比对。
        _real_exe = os.path.realpath(sys.executable).lower()
    _self_exe = (sys.executable or "").lower().replace("\\", "/")
    _inj = os.environ.get("PYTHONEXECUTABLE") or ""
    if _IS_WIN:
        _bad = ((not _real_exe and _self_exe != _expected_exe)
                or (_real_exe and _real_exe != _expected_exe) or bool(_inj))
    else:
        _venv_bin = str(PROJECT_ROOT / ".venv" / "bin").lower()
        _in_venv = _self_exe.startswith(str(_venv_bin))
        _bad = (not _in_venv and _real_exe != _expected_exe) or bool(_inj)
    if _bad:
        _msg = (f"[P604-加固] main.py 拒绝: real_exe={_real_exe or _self_exe} "
                f"expected={_expected_exe} "
                f"PYTHONEXECUTABLE={_inj or '(无)'} pid={os.getpid()}")
        try:
            _g = PROJECT_ROOT / "data" / "state" / "p604_gate.log"
            _g.parent.mkdir(parents=True, exist_ok=True)
            _g.write_text(_msg + "\n", encoding="utf-8")
        except Exception:
            pass
        print(_msg, flush=True)
        # 拒绝启动必须返回非零退出码：旧版 sys.exit(0) 会被看门狗/调用方
        # 误判为正常退出，掩盖“被闸门拒绝”这一失败。
        sys.exit(2)
except Exception:
    pass  # 闸门失败不阻断（保守：系统本身有 P490 治理兜底）

sys.path.insert(0, str(PROJECT_ROOT))
# [P879-9] uv base 直链自注入 .venv site-packages（同 audio_worker.py _SITE 模式）：
# watchdog 直拉 pyvenv.cfg home（uv base）后 sys.prefix=base 目录，不含
# .venv\Lib\site-packages——torch 等依赖包全在 .venv，不注入则
# ModuleNotFoundError: No module named 'torch' 启动即崩（10-25 实测
# watchdog 每分钟拉起→崩→再拉循环）。shim 转发路径（prefix=.venv）天然包含，
# 此注入幂等无害（路径已在时跳过）。
_venv_sp = str(PROJECT_ROOT / ".venv" / "Lib" / "site-packages")
if os.path.isdir(_venv_sp) and _venv_sp not in sys.path:
    sys.path.insert(0, _venv_sp)
# POSIX venv site-packages 布局：.venv/lib/python3.x/site-packages（Windows 分支上方）
if not _IS_WIN:
    for _sp in (PROJECT_ROOT / ".venv" / "lib").glob("python3*/site-packages"):
        if str(_sp) not in sys.path:
            sys.path.insert(0, str(_sp))

# [P1035 §32] 必须在 P608 torch import 之前注入 .venv\Library\bin（c10_xpu.dll 等
# Intel oneAPI 运行时）。否则 main.py 下方 P608 闸门的 `import torch` 解析到 .venv
# torch 2.14.1+xpu，c10_xpu.dll 因 DLL 搜索路径未配置而 WinError 126 失败；
# 而 torch/__init__.py line 54 `from torch._utils import ...` 在 line 309
# `_load_dll_libraries()` 之前已把 torch._utils / torch._utils_internal 等纯 Python
# 子模块载入 sys.modules——主模块失败被清出 sys.modules，子模块残留。随后
# start.py PATH 注入后二次 `import torch` 成功，但 CPython `_find_and_load_unlocked`
# 对子模块缓存命中直接 return，跳过 setattr(parent, submodule)，导致新 torch 包
# 对象上 hasattr(torch,'_utils')=False。torch.save/load 内部 pickler 引用
# torch._utils._rebuild_tensor_v2 时抛 AttributeError，65 次/进程。
# start.py:27-29 已有同款注入，但 main.py:142 在 start.py runpy 之前就 import torch，
# 此处必须补齐。
_venv_rt = str(PROJECT_ROOT / ".venv" / "Library" / "bin")
if os.path.isdir(_venv_rt) and _venv_rt not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _venv_rt + os.pathsep + os.environ.get("PATH", "")
del _venv_rt

# [P608 第3轮] import 级原生禁入闸 + XPU 禁用——必须在一切重型/原生 import 之前
# （install_log_tree、runpy 加载 start.py 之前）。读 component_registry.layering：
#   1) enable_native=false → 名单内原生库 import 即 ImportError([P608-native-gate])，被 L8 降级接住；
#   2) disable_xpu=true → 装配早期把 torch.xpu.is_available 拦成 False，SYCL 运行时不加载。
# 钩子自身失败绝不阻断启动。
try:
    import yaml as _p608_yaml
    with open(PROJECT_ROOT / "configs" / "common" / "registries" / "component_registry.yaml",
              "r", encoding="utf-8") as _f:
        _p608_lay = (_p608_yaml.safe_load(_f) or {}).get("layering") or {}
    if _p608_lay.get("enabled", False):
        if not _p608_lay.get("enable_native", False):
            _p608_bl = set(_p608_lay.get("native_import_blocklist") or [])

            class _P608NativeGateFinder:
                _p608_gate = True

                def find_spec(self, name, path=None, target=None):
                    # 点分名前缀命中名单（cv2 / cv2.video_io / onnxruntime.x 全拦）
                    root = (name or "").split(".")[0]
                    if root in _p608_bl:
                        raise ImportError(
                            "[P608-native-gate] 禁入原生模块 %r (enable_native=false；"
                            "名单见 component_registry.layering.native_import_blocklist)" % name)
                    return None

            if not any(getattr(m, "_p608_gate", False) for m in sys.meta_path):
                sys.meta_path.insert(0, _P608NativeGateFinder())
            print("[P608-native-gate] 已启用(early): %s" % sorted(_p608_bl), flush=True)
        # [P610] 主进程默认保留 torch.xpu 禁用补丁：SYCL/LevelZero 运行时默认不进主进程。
        # XPU 推理搬到独立 worker 子进程（inference_runtime=worker_xpu），主进程只做 CPU 编排。
        # [P867] 2026-10-22：XPU 冒烟验证通过（torch 2.14.1+xpu + 驱动 32.0.101.9150，
        #   P776 mkl_tbb_thread dll 序数错误未复现；ModularAttention 3.4M 参数真实前向/反向
        #   含 flash attention 在 XPU 稳定、权重 NaN=0）。放开方式：环境变量
        #   TIANDAO_MAIN_XPU_ENABLE=1 时不禁用（训练 device=auto → XPU 加速）；
        #   默认仍禁用保持 P610 防线；异常时去掉环境变量即回滚，零代码改动。
        if (os.environ.get("TIANDAO_MAIN_XPU_ENABLE") != "1"
                and os.environ.get("TIANDAO_WORKER_ROLE") != "inference_xpu"):
            import torch as _p608_torch
            if hasattr(_p608_torch, "xpu"):
                _p608_torch.xpu.is_available = lambda: False  # type: ignore[assignment]
                try:
                    _p608_torch.xpu.device_count = lambda: 0  # type: ignore[assignment]
                except Exception:
                    pass
            print("[P610-main-gate] 主进程 torch.xpu 已禁用（SYCL 不进主进程；XPU 推理走 worker）", flush=True)
except Exception as _p608_e:  # noqa: BLE001 — 钩子失败绝不阻断启动
    try:
        print("[P608-gate] early 钩子未启用: %s" % _p608_e, flush=True)
    except Exception:
        pass

# [P514] 日志树：在首个 logging.getLogger() 之前安装（setLoggerClass 全覆盖）
try:
    from common.L2_0_tools.logging.unified_logger import install_log_tree
    install_log_tree()
except Exception:
    pass


def _translate_args(argv):
    """把旧风格参数翻译成 start.py 的命令风格"""
    args = list(argv[1:])
    if not args:
        return ["start"]
    
    # 如果第一个参数已经是有效命令，直接用
    valid_commands = {
        "start", "stop", "mobile", "train", "pretrain", "adaptive",
        "audio", "multimodal", "paradigms", "diagnose",
        "verify", "test", "full", "export"
    }
    if args[0] in valid_commands:
        # 过滤掉 start.py 不认识的参数（--no-camera 等）
        filtered = []
        skip_next = False
        for a in args[1:]:
            if skip_next:
                skip_next = False
                continue
            # 这些参数 start.py 不认识，过滤掉
            if a in ("--no-camera", "--no-mic", "--device"):
                if a == "--device":
                    skip_next = True  # 跳过下一个值
                continue
            if a.startswith("--device="):
                continue
            filtered.append(a)
        return [args[0]] + filtered
    
    # 旧风格：--train-steps 翻译成 train 命令
    if "--train-steps" in args:
        idx = args.index("--train-steps")
        steps = args[idx + 1] if idx + 1 < len(args) else "100"
        return ["train", "--steps", steps]
    
    # 其他情况，默认 start
    return ["start"] + args


def main():
    """唯一主入口：转发到 scripts/start.py 的核心启动逻辑"""
    _start_py = PROJECT_ROOT / "scripts" / "start.py"
    if not _start_py.exists():
        print(f"错误: 找不到核心启动逻辑 {_start_py}")
        sys.exit(1)
    
    # [P510] 心跳线程：周期写 data/state/heartbeat.json（看门狗卡死检测用——
    #   进程活着但无响应时看门狗通过心跳超时判定卡死并重启）。
    try:
        import json as _json
        import threading as _threading
        _hb_path = PROJECT_ROOT / "data" / "state" / "heartbeat.json"
        _hb_path.parent.mkdir(parents=True, exist_ok=True)

        def _heartbeat():
            while True:
                try:
                    _hb_path.write_text(
                        _json.dumps({"ts": time.time()}), encoding="utf-8")
                except Exception as _e:  # noqa: BLE001 — 心跳失败必须可见（不静默）
                    print(f"[P510] 心跳写入失败: {_e}")
                time.sleep(10)

        _hb = _threading.Thread(target=_heartbeat, daemon=True)
        _hb.start()
        print("[P510] 心跳线程启动（data/state/heartbeat.json，10s 周期）")
    except Exception:
        pass  # 心跳失败不阻断系统启动
    
    # 翻译参数
    sys.argv = [sys.argv[0]] + _translate_args(sys.argv)
    
    # 动态加载并执行
    import runpy
    runpy.run_path(str(_start_py), run_name="__main__")


if __name__ == "__main__":
    main()
