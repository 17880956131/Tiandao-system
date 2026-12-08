# -*- coding: utf-8 -*-
"""P510 自适应设备治理 —— 看门狗守护进程 + P511 EvolutionDriver Phase 1

崩溃检测 + 自动降级重启（第 2 层机制）：
  - 读 configs/systems/adaptive_device.yaml（watchdog 参数）
  - 读 data/state/adaptive_device.json（崩溃计数/状态/时间）
  - 启动主进程（python main.py start）→ 监控（wait 退出码）
  - 崩溃（退出码非 0）→ 计数 + 冷却 + 自动重启
  - 连续崩溃达阈值 → CPU-STABLE 降级（TIANDAO_NO_GPU=1，冷却后恢复试探）

P511 主动化（Phase 1——从被动降级升级为主动自适应）：
  - 启动时探测驱动/依赖版本 → evolution_manifest.json 登记
  - diff 上次登记 → 版本变化 → 重置降级（自动回归 GPU 试探——环境已变，旧崩溃记录不适用）
  - 无变化 → 保持崩溃反馈驱动（CPU-STABLE 冷却照常）

用法：python scripts/adaptive_watchdog.py   （替代直接 main.py start）
"""
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# [P502-v10 加固] P490 单线程治理必须早于任何 torch import——
# watchdog 自身（probe_versions → import torch）此前缺治理：
# MKL 多线程初始化 → 线程清理时 mkl_tbb_thread.3.dll 卸载竞态
# （0xc0000005/_ctypes 崩溃 / 延迟加载序数错误 0xc06d007f，2026-10-07 12:28
# watchdog 进程 _ctypes.pyd 崩溃实证）。与 main.py 顶部治理同款。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("MKL_DOMAIN_NUM_THREADS", "MKL_BLAS=1")
os.environ.setdefault("TIANDAO_FORCE_SINGLE_THREAD", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


import logging
_logger = logging.getLogger(__name__)
def _main_process_alive() -> bool:
    """[P502-v10] 查系统进程树是否仍有 main.py start 存活（venv stub 误报防护）。

    watchdog Popen 的是 venv stub（.venv\\Scripts\\python.exe），stub 转发到
    python-sdk base 后可能先返回 0；只有 base 里真正运行 main.py 的进程
    才代表系统存活。查询失败时保守返回 True（继续守护，不误退）。
    """
    try:
        _out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
             "| Where-Object { $_.CommandLine -match 'main\\.py start' } "
             "| Measure-Object | Select-Object -ExpandProperty Count"],
            capture_output=True, text=True, timeout=20, cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # [P879] 弹窗治理
        )
        _n = int((_out.stdout or "0").strip() or 0)
        return _n > 0
    except Exception:  # noqa: BLE001 — 查询失败保守继续守护
        return True


def load_config():
    try:
        import yaml
        with open(os.path.join(ROOT, "configs", "systems",
                               "adaptive_device.yaml"), encoding="utf-8") as f:
            return yaml.safe_load(f).get("adaptive_device", {})
    except Exception:
        return {}


def _resolve_base_python(root: str) -> str:
    """[P879-9] 解析 .venv/pyvenv.cfg 的 home（裸 base 解释器），与
    mcp_hub / xpu / audio worker 启动解析同源；失败返回空串。"""
    try:
        _cfg_p = os.path.join(root, ".venv", "pyvenv.cfg")
        if os.path.exists(_cfg_p):
            with open(_cfg_p, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _s = _line.strip()
                    if _s.lower().startswith("home") and "=" in _s:
                        _home = _s.split("=", 1)[1].strip()
                        if _home and os.path.isfile(
                                os.path.join(_home, "python.exe")):
                            return os.path.join(_home, "python.exe")
    except Exception as e:
        _logger.debug("_resolve_base_python 操作失败: %s", e)
    return ""


def python_exe(cfg):
    """[P515-C15] 主进程解释器统一：配置 interpreter 优先（默认 .venv），
    避免 python-sdk 等不完整环境（缺 ultralytics/gguf/sentencepiece →
    运行期 0xc06d007f DLL 延迟加载崩溃）。无配置回退 sys.executable。

    [P879-9] 配置指向 .venv shim 时优先解析 pyvenv.cfg home（裸 base），
    灭 shim CreateProcessW 转发"监督桩+真身"成对进程；解析失败再回退 shim。"""
    interp = cfg.get("interpreter")
    if (interp
            and interp.replace("\\", "/").rstrip("/").endswith(
                ".venv/Scripts/python.exe")):
        _base = _resolve_base_python(ROOT)
        if _base:
            return _base
    if interp and os.path.exists(interp):
        return interp
    # 相对路径：相对项目根解析（watchdog 可从任意 cwd 启动，如计划任务）
    if interp and os.path.exists(os.path.join(ROOT, interp)):
        return os.path.join(ROOT, interp)
    return sys.executable


def load_state(state_file):
    try:
        with open(state_file, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"crashes": 0, "state": "GPU-OK", "last_crash": None,
                "downgraded_at": None}


def save_state(state_file, state):
    os.makedirs(os.path.dirname(state_file), exist_ok=True)
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def snapshot_logs(reason):
    """[P510-审计加固] 崩溃/卡死重启前保留主日志快照（防覆盖丢证据）。

    10:11→10:15 崩溃原因因 tiandao.log 被重启实例覆盖而丢失 → 重启动作前
    复制 tiandao.log 为 crash_snapshot_<ts>_<reason>.log。失败不阻断重启。
    """
    try:
        import shutil
        ts = time.strftime("%Y%m%d_%H%M%S")
        _src = os.path.join(ROOT, "logs", "tiandao.log")
        if os.path.exists(_src) and os.path.getsize(_src) > 0:
            _dst = os.path.join(
                ROOT, "logs", f"crash_snapshot_{ts}_{reason}.log")
            shutil.copyfile(_src, _dst)
            print(f"[P510] 崩溃前日志快照 → {os.path.basename(_dst)}")
    except Exception as _e:  # noqa: BLE001 — L8 快照失败不阻断
        print(f"[P510] 崩溃前日志快照失败(忽略): {_e}")


def decide_device(cfg, state):
    """第 3 层简化：状态机决策当前设备模式"""
    recover_min = cfg.get("watchdog", {}).get("recover_after_minutes", 30)
    threshold = cfg.get("watchdog", {}).get("crash_threshold", 2)
    st = state.get("state", "GPU-OK")
    if st == "CPU-STABLE" and state.get("downgraded_at"):
        # 冷却期判断：超过 recover_after_minutes → 试探恢复 GPU（GPU-PROBE）
        if time.time() - state["downgraded_at"] >= recover_min * 60:
            state["state"] = "GPU-PROBE"
            save_state(state_file(), state)
            return False  # GPU（探针成功即恢复；失败下一轮回 CPU）
        return True  # 冷却未过 → CPU
    if st == "WATCHING" and state.get("crashes", 0) >= threshold:
        state["state"] = "CPU-STABLE"
        state["downgraded_at"] = time.time()
        save_state(state_file(), state)
        return True
    return False


def state_file():
    # 测试隔离：P510_STATE_FILE 存在时用它（验证不碰正式状态文件）
    override = os.environ.get("P510_STATE_FILE")
    if override:
        return os.path.join(ROOT, override) if not os.path.isabs(override) else override
    cfg = load_config()
    return os.path.join(ROOT, cfg.get("state_file", "data/state/adaptive_device.json"))


def manifest_file():
    """[P511] 版本登记表路径（配置可覆盖——测试隔离 P511_MANIFEST_FILE）"""
    override = os.environ.get("P511_MANIFEST_FILE")
    if override:
        return os.path.join(ROOT, override) if not os.path.isabs(override) else override
    cfg = load_config()
    return os.path.join(ROOT, cfg.get("evolution", {}).get(
        "manifest_file", "data/state/evolution_manifest.json"))


def probe_driver_version():
    """[P511] 驱动版本探测（Windows 注册表——Intel GPU）
    返回 dict；失败返回 unknown（不阻塞看门狗）。"""
    try:
        import winreg
        key_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as parent:
            for i in range(16):
                try:
                    with winreg.OpenKey(parent, f"{i:04d}") as k:
                        desc = winreg.QueryValueEx(k, "DriverDesc")[0]
                        ver = winreg.QueryValueEx(k, "DriverVersion")[0]
                        low = desc.lower()
                        if "arc" in low or "intel" in low:
                            return {"name": desc, "version": ver}
                except (FileNotFoundError, OSError):
                    continue
    except Exception as e:
        _logger.debug("probe_driver_version 操作失败: %s", e)
    return {"name": "unknown", "version": "unknown"}


def probe_versions():
    """[P511] 探测当前驱动/依赖版本（能力矩阵登记源）"""
    import torch
    versions = {
        "driver": probe_driver_version(),
        "deps": {
            "torch": getattr(torch, "__version__", "?"),
            "gguf": _pkg_version("gguf"),
        },
    }
    return versions


def _pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "?"


def load_manifest(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_manifest(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data["generated_at"] = time.time()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def detect_change(old, new):
    """[P511] diff 版本登记表——返回变化描述 dict；无变化返回 None"""
    if not old:
        return {"first_run": True}
    old_d = old.get("driver", {}).get("version")
    new_d = new.get("driver", {}).get("version")
    old_t = old.get("deps", {}).get("torch")
    new_t = new.get("deps", {}).get("torch")
    old_g = old.get("deps", {}).get("gguf")
    new_g = new.get("deps", {}).get("gguf")
    changes = {}
    if old_d != new_d:
        changes["driver"] = f"{old_d} → {new_d}"
    if old_t != new_t:
        changes["deps.torch"] = f"{old_t} → {new_t}"
    if old_g != new_g:
        changes["deps.gguf"] = f"{old_g} → {new_g}"
    return changes or None


def _probe_xpu_capability() -> bool:
    """[P502-v10d] 隔离进程实测 XPU 能力（torch.xpu.is_available）。

    用 .venv 解释器起独立子进程探测——XPU DLL 问题只崩探测进程，不伤
    watchdog 自身（watchdog 不直接 import torch）。探测失败/不可用 → False，
    供 P511 变更响应做能力门：版本变化但 XPU 不可用 → 不重置 GPU-PROBE，
    避免"版本一变化就无谓 GPU 试探→崩溃→降级"循环。
    """
    try:
        _cfg = load_config()
        _py = python_exe(_cfg)
        _r = subprocess.run(
            [_py, "-c",
             "import torch;"
             "print(hasattr(torch,'xpu') and torch.xpu.is_available())"],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )
        return "True" in (_r.stdout or "")
    except Exception:  # noqa: BLE001 — 探测失败保守按不可用
        return False


def _probe_capability_snapshot() -> dict:
    """[P511-scal] 隔离子进程探测硬件能力快照（vram_gb/gpu_count/device_type）。

    watchdog 自身不 import torch（XPU DLL 崩溃防护），全部探测在子进程中完成。
    子进程崩溃/超时/不可用 → 返回空快照（vram=0,gpu=0），由协调器判 baseline，
    不会误触发扩容。测试可用环境变量 P511_SCAL_MOCK_SNAPSHOT（JSON 字符串）注入。
    """
    mock = os.environ.get("P511_SCAL_MOCK_SNAPSHOT")
    if mock:
        try:
            return json.loads(mock)
        except Exception as e:
            _logger.debug("_probe_capability_snapshot 操作失败: %s", e)
    try:
        _cfg = load_config()
        _py = python_exe(_cfg)
        # 子进程一次性输出 JSON 快照；任何 torch/xpu 异常都在子进程内吞掉
        _code = (
            "import json,torch\n"
            "snap={'vram_gb':0.0,'gpu_count':0,'device_type':'unknown'}\n"
            "try:\n"
            "  if hasattr(torch,'xpu') and torch.xpu.is_available():\n"
            "    n=torch.xpu.device_count()\n"
            "    p=torch.xpu.get_device_properties(0)\n"
            "    snap={'vram_gb':float(p.total_memory)/1024**3,"
            "'gpu_count':int(n),'device_type':'xpu'}\n"
            "  elif torch.cuda.is_available():\n"
            "    n=torch.cuda.device_count()\n"
            "    p=torch.cuda.get_device_properties(0)\n"
            "    snap={'vram_gb':float(p.total_memory)/1024**3,"
            "'gpu_count':int(n),'device_type':'cuda'}\n"
            "except Exception as e:\n"
            "  snap={'vram_gb':0.0,'gpu_count':0,'device_type':'probe_failed'}\n"
            "print('SNAP:'+json.dumps(snap))"
        )
        _r = subprocess.run(
            [_py, "-c", _code],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )
        for line in (_r.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("SNAP:"):
                return json.loads(line[len("SNAP:"):])
    except Exception as e:  # noqa: BLE001 — 探测失败保守空快照
        print(f"[P511-scal] 能力快照探测失败（保守空快照，不触发扩容）: {e}")
    return {"vram_gb": 0.0, "gpu_count": 0, "device_type": "unknown"}


def main():
    cfg = load_config()

    # [P510-审计加固] 解释器硬闸门：仅允许 .venv 运行 watchdog。
    # 与 start.py 解释器锁同向但补其盲区——python-sdk watchdog 不走 start.py
    # 路径（直接 Popen main.py），start.py 锁拦不住它，残缺环境（torch+cpu、
    # 缺 gguf/sentencepiece/openvino）持续拉 main.py → 0xc06d007f 崩溃循环
    # → P510 反复降级 CPU。非 .venv 且 .venv 存在 → 拒绝退出，掐断双实例链。
    _self = (sys.executable or "").lower().replace("\\", "/")
    _venv_ok = ".venv" in _self or ".venv" in (sys.prefix or "").lower().replace("\\", "/")
    if not _venv_ok:
        _venv_py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
        if os.path.exists(_venv_py):
            print(f"[P510-审计加固] watchdog: 拒绝运行——当前解释器非 .venv"
                  f"（{sys.executable}）。python-sdk 等残缺环境缺 gguf/"
                  f"sentencepiece/openvino → 运行期 0xc06d007f 崩溃。请用 .venv 启动。",
                  flush=True)
            sys.exit(0)

    # [P515 入口收敛] 看门狗自身单实例锁：已有 watchdog 实例 → 退出码 0 收敛。
    # 背景：start_service.bat 与 adaptive_watchdog 双守护并存互不知晓、反复
    # 拉起系统（每次启动 30s~3min 装配烧电）。收敛后看门狗是唯一守护者，
    # 重复拉起在此被拦；退出码 0 = 拉起方（计划任务等）视为正常退出，不再拉。
    try:
        from common.L2_0_tools.process.pid_lock import acquire_pid_lock
        _ok, _msg = acquire_pid_lock(
            Path(ROOT) / "data" / "states" / "adaptive_watchdog.pid")
        if not _ok:
            print("[P510] watchdog: 已有看门狗实例运行中 → "
                  "本次退出（单实例收敛，退出码 0）")
            sys.exit(0)
    except Exception as e:
        print(f"[P510] watchdog: 看门狗单实例锁初始化失败 {e} → 无锁继续")

    if not cfg.get("enabled", True):
        print("[P510] 自适应设备治理未启用——直接启动主进程")
        env = dict(os.environ)
        env["PYTHONPATH"] = "src"
        p = subprocess.run([python_exe(cfg), "main.py", "start"],
                           cwd=ROOT, env=env,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        sys.exit(p.returncode)

    wd = cfg.get("watchdog", {})
    # 测试隔离：P510_COOLDOWN env 覆盖冷却（验证用）
    cooldown = int(os.environ.get("P510_COOLDOWN") or wd.get("cooldown_seconds", 60))
    threshold = wd.get("crash_threshold", 2)
    sfile = state_file()
    state = load_state(sfile)

    # [P515 入口收敛] FATAL 早退：连续崩溃超上限 → 需人工介入（P510 原语义）。
    # 计划任务/服务脚本反复拉起 watchdog 时，若无此检查每次都会白做环境诊断
    # 甚至再次拉起系统装配 → 烧电。FATAL 下直接退出（退出码 0 = 拉起方收敛）。
    if state.get("state") == "FATAL":
        print("[P510] watchdog: 状态=FATAL（连续崩溃超上限，需人工介入）→ "
              "本次退出，不拉起系统（避免反复烧电）。人工修复后清除 "
              "data/state/adaptive_device.json 的 FATAL 状态即可恢复守护。")
        sys.exit(0)

    # [P511] EvolutionDriver Phase 1：版本探测 → diff → 变化则重置降级（自动回归试探）
    # [P502-v10d] 能力门: 版本变化时先隔离进程实测 XPU 能力——能力可用才重置
    # GPU-PROBE 试探；不可用则保持当前状态（避免"版本一漂移就无谓 GPU 试探→
    # 崩溃→降级"循环，如 openvino 2026.2.1→2026.3.1 合理升级被误触发）。
    evolution_enabled = cfg.get("evolution", {}).get("enabled", True)
    if evolution_enabled:
        try:
            mfile = manifest_file()
            old_manifest = load_manifest(mfile)
            current = probe_versions()
            changes = detect_change(old_manifest, current)
            if changes:
                if _probe_xpu_capability():
                    print(f"[P511] EvolutionDriver: 版本变化 {changes} + XPU 能力实测可用"
                          f" → 重置降级（自动回归 GPU 试探）")
                    state = {"crashes": 0, "state": "GPU-PROBE",
                             "last_crash": None, "downgraded_at": None}
                    save_state(sfile, state)
                else:
                    print(f"[P511] EvolutionDriver: 版本变化 {changes} 但 XPU 能力实测"
                          f"不可用 → 保持当前状态（能力门拦截，不重置降级）")
            save_manifest(mfile, current)
        except Exception as e:
            print(f"[P511] EvolutionDriver: 版本探测失败 {e}（不影响看门狗）")

    # [P511-scal] Phase 4：算力增加→自动扩容协调链
    # 档位判定 → 扩容决策 → 三目标（dim_growth_ratio / activation_rate /
    # team_up_rate）分发并落盘 data/state/scaling_decision.json。
    # 档位未上升 → 不扩容；任何异常被协调器吞掉，不阻断看门狗主流程。
    scaling_cfg = cfg.get("scaling", {}) or {}
    if scaling_cfg.get("enabled", True):
        try:
            from common.L4_0_engines.hardware.scaling_coordinator import (
                run_scaling_chain,
                ScalingCoordinator,
            )
            coord = ScalingCoordinator(config=scaling_cfg)
            old_snap = coord.load_last_snapshot()
            new_snap = _probe_capability_snapshot()
            print(f"[P511-scal] 触发: old={old_snap} new={new_snap}")
            decision = run_scaling_chain(old_snap, new_snap, config=scaling_cfg)
            if decision:
                print(f"[P511-scal] 扩容决策生效: {decision.get('old_tier')}"
                      f"→{decision.get('new_tier')} targets={decision.get('targets')}")
            else:
                print("[P511-scal] 无扩容（档位未上升或已禁用）")
        except Exception as e:  # noqa: BLE001 — 扩容链不阻断看门狗
            print(f"[P511-scal] 扩容链异常（不影响看门狗）: {e}")

    run_count = 0
    while True:
        # [P502-v10h 接管模式] 已有 main.py start 存活（用户手动拉起/其他源）
        # → 不重复 Popen（防 watchdog+手动 main 双实例——2026-10-07 13:40
        # 双 main 事故路径），等待其退出后本循环才接管拉起。Popen 的是
        # .venv stub，退出码 0 可能只是 stub 转发返回——用 _main_process_alive
        # 查真实进程树。用户停整个系统的正确姿势：先停 watchdog 再停 main
        # （否则 main 退出后 watchdog 会按常驻守护语义拉起）。
        if _main_process_alive():
            print(f"[P510] watchdog: 已有 main.py start 存活 → 等待退出后接管"
                  f"（防双实例，每 30s 复查）", flush=True)
            time.sleep(30)
            continue
        use_cpu = decide_device(cfg, state)
        env = dict(os.environ)
        env["PYTHONPATH"] = "src"
        env["PATH"] = os.path.join(ROOT, ".venv", "Library", "bin") + os.pathsep + env.get("PATH", "")
        if use_cpu:
            env["TIANDAO_NO_GPU"] = "1"
            print(f"[P510] watchdog: 设备=CPU（状态={state['state']}，"
                  f"崩溃#{state['crashes']}）")
        else:
            env.pop("TIANDAO_NO_GPU", None)
            print(f"[P510] watchdog: 设备=GPU（状态={state['state']}）")

        run_count += 1
        # 测试钩子：P510_MOCK_CMD 存在时用它代替 main.py start（验证守护循环用）
        mock_cmd = os.environ.get("P510_MOCK_CMD")
        try:
            if mock_cmd:
                p = subprocess.Popen(mock_cmd.split(), cwd=ROOT, env=env,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            else:
                p = subprocess.Popen([python_exe(cfg), "main.py", "start"],
                                     cwd=ROOT, env=env,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            # 心跳/退出轮询（[P510] 卡死检测——进程活着但无响应）
            grace = int(os.environ.get("P510_HB_GRACE")
                        or wd.get("heartbeat_grace_seconds", 60))
            hb_timeout = int(os.environ.get("P510_HB_TIMEOUT")
                             or wd.get("heartbeat_timeout_seconds", 600))
            hb_file = os.path.join(ROOT, "data", "state", "heartbeat.json")
            grace_deadline = time.time() + grace
            # [P560 2026-10-07] 装配宽限期：全脑装配实测需 ~11 分钟（早期注释
            # "30s~3min" 严重低估），心跳窗口 60+120s 必然在装配期误判 hang →
            # 误杀重启 → 烧电循环。装配宽限期（默认 900s）内不判 hang，
            # 之后恢复心跳判定（装配完成后心跳停更 = 真卡死才杀）。
            assembly_grace = int(os.environ.get("P510_ASSEMBLY_GRACE")
                                 or wd.get("assembly_grace_seconds", 900))
            start_ts = time.time()
            code = None
            while True:
                rc = p.poll()
                if rc is not None:
                    code = rc
                    break
                if (time.time() > grace_deadline
                        and time.time() - start_ts > assembly_grace):
                    stale = True
                    try:
                        with open(hb_file, encoding="utf-8") as f:
                            ts = json.load(f).get("ts", 0)
                        stale = (time.time() - ts) > hb_timeout
                    except Exception:
                        stale = True  # 心跳文件缺失 → 视为卡死
                    if stale:
                        print(f"[P510] watchdog: 心跳超时（>{hb_timeout}s 无更新）"
                              f"→ 判定卡死，强制重启")
                        snapshot_logs("hang")
                        p.kill()
                        try:
                            p.wait(timeout=30)
                        except Exception as e:
                            _logger.debug("main 操作失败: %s", e)
                        code = -2  # 卡死标记（非崩溃）
                        break
                time.sleep(10)
        except KeyboardInterrupt:
            print("[P510] watchdog: 手动中断，退出")
            if 'p' in locals():
                p.kill()
            break
        except Exception as e:
            print(f"[P510] watchdog: 启动失败 {e}")
            time.sleep(cooldown)
            continue

        if code == 0:
            # [P502-v10 加固] venv stub 转发链误报：watchdog Popen 的是
            # .venv\Scripts\python.exe（stub 启动器），其返回码 0 不代表
            # base 解释器（python-sdk）里的 main 已退出——2026-10-07 13:16
            # 实证：stub 退出码 0 → watchdog 误判"正常退出"退出守护，
            # 实际 base main 仍存活运行（孤儿无守护）。退出前查进程树，
            # 仍有 main.py start 存活 → 继续守护（不 break）。
            if _main_process_alive():
                print("[P510] watchdog: stub 退出但 main 进程仍存活"
                      " → 继续守护（venv 转发链误报拦截）")
                time.sleep(cooldown)
                continue
            print("[P510] watchdog: 主进程正常退出")
            break
        # 崩溃（退出码非 0——0xc06d007f 等）
        state["crashes"] = state.get("crashes", 0) + 1
        state["last_crash"] = time.time()
        state["state"] = "WATCHING"
        save_state(sfile, state)
        snapshot_logs(f"crash_{code}")
        print(f"[P510] watchdog: 崩溃#{state['crashes']}（退出码={code}）→ "
              f"冷却 {cooldown}s 后重启")
        # 防无限重启风暴：超过最大重启次数后停止（需人工介入）
        max_restarts = wd.get("max_restarts", 5)
        if state["crashes"] > max_restarts:
            state["state"] = "FATAL"
            save_state(sfile, state)
            print(f"[P510] watchdog: 崩溃#{state['crashes']} 超过上限 "
                  f"{max_restarts} → FATAL 停止（需人工介入）")
            break
        if state["crashes"] >= threshold:
            state["state"] = "CPU-STABLE"
            state["downgraded_at"] = time.time()
            save_state(sfile, state)
            print(f"[P510] watchdog: 连续崩溃达阈值 {threshold} → "
                  f"CPU-STABLE 降级（冷却 {wd.get('recover_after_minutes', 30)}min 后试探恢复）")
        time.sleep(cooldown)


if __name__ == "__main__":
    main()
