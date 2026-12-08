#!/usr/bin/env python3
"""天道系统跨机初始化 — WPS云盘同步后的首次运行

WPS云盘同步说明:
  - 云盘把整个 Tiandao-system 文件夹从 A 电脑搬到 B 电脑
  - 文件完全一致, 但:
    ① 虚拟环境(tiandao_venv)不在项目内 → 不存在
    ② 绝对路径 C:\\Users\\17880\\... → 用户名变了
    ③ pip 包未安装
  - 每次换电脑, 第一次运行时执行: python setup.py
"""
import os, sys, json, subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")


def ensure_dirs():
    for d in ["data", "data/checkpoints", "data/states", "data/knowledge", "logs"]:
        os.makedirs(os.path.join(PROJECT_ROOT, d), exist_ok=True)
    print("  [OK] 数据目录已就绪")


def fix_paths():
    """修复 launcher_config.json 中的硬编码路径

    原因: WPS云盘从A电脑同步到B电脑后,
         如果配置文件里写了绝对路径, 会导致读取失败.
         现在统一改为相对路径, setup.py 每次自动更新.
    """
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "launcher_config.json")
    if not os.path.exists(cfg_path):
        cfg = {"auto_detect": True, "debug": False}
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    # 用相对路径覆盖 (云盘同步后自动适配)
    cfg["project_root"] = "."
    cfg["src_path"] = "./src"
    cfg["lib_path"] = "./lib"
    cfg["data_path"] = "./data"
    cfg["logs_path"] = "./logs"
    cfg["auto_detect"] = True

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("  [OK] launcher_config.json → 相对路径 (云盘兼容)")


def fix_venv_script():
    """清除 activate_venv.bat 中另一个电脑的 venv 路径"""
    bat_path = os.path.join(PROJECT_ROOT, "activate_venv.bat")
    if os.path.exists(bat_path):
        with open(bat_path, "r", encoding="utf-8") as f:
            content = f.read()
        if "C:\\Users" in content and "tiandao_venv" in content:
            content = (
                "@echo off\n"
                "REM 虚拟环境路径已自动适配当前机器\n"
                "REM 如果项目自带 .venv 目录: call %~dp0.venv\\Scripts\\activate.bat\n"
                "REM 如果已全局安装依赖: 直接运行即可, 无需激活\n"
                "echo 天道系统 — 跳过虚拟环境激活 (依赖已全局安装或使用 setup.py)\n"
            )
            with open(bat_path, "w", encoding="utf-8") as f:
                f.write(content)
            print("  [OK] activate_venv.bat 硬编码路径已清除")


def check_deps():
    """检查 + 自动安装缺失依赖"""
    required = {
        "numpy": "numpy", "flask": "flask", "PIL": "Pillow",
        "scipy": "scipy", "requests": "requests", "psutil": "psutil",
        "yaml": "pyyaml",
        # 管道开源组件 (pipeline OSS)
        "mss": "mss",
        "pyautogui": "pyautogui",
        "pynput": "pynput",
        "networkx": "networkx",
        "cv2": "opencv-python",
    }
    # snntorch 可选 (仅当 torch 已安装时才要求)
    try:
        import torch
        required["snntorch"] = "snntorch"
    except ImportError:
        pass
    missing = []
    for mod, pkg in required.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"\n  [FIX] 云盘同步后缺少依赖, 自动安装: {' '.join(missing)}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install"] + missing,
            cwd=PROJECT_ROOT,
        )
        print("  [OK] 依赖安装完成")
    else:
        print("  [OK] 所有核心依赖已就绪")


def check_python():
    vi = sys.version_info
    print(f"  Python {vi.major}.{vi.minor}.{vi.micro}")
    if vi < (3, 10):
        print(f"  [WARN] 需要 Python 3.10+, 当前 {vi.major}.{vi.minor}")
        return False
    return True


def create_env_file():
    """写入 .env

    版本号取自唯一事实源 common/L1_0_definitions/version.py (P312 修复):
      旧写法 `from tiandao.version import VERSION` 依赖不存在的顶层包
      src/tiandao 是空壳命名空间包(仅 _stubs/plugins), 会抛 ModuleNotFoundError
      且不在 try/except 内 → 直接崩溃中断初始化.
      现改为读真源, 且失败仅降级不阻断.
    """
    if SRC_PATH not in sys.path:
        sys.path.insert(0, SRC_PATH)
    version = "unknown"
    try:
        from common.L1_0_definitions.version import VERSION as _VERSION
        version = _VERSION
    except Exception as e:
        print(f"  [WARN] 版本号读取失败(不阻断初始化): {e}")

    env_path = os.path.join(PROJECT_ROOT, ".env")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write(f"TIANDAO_PROJECT_ROOT={PROJECT_ROOT}\n")
        f.write(f"TIANDAO_MODEL_VERSION={version}\n")
    print("  [OK] .env 已更新为当前项目路径")


def main():
    print("=" * 60)
    print("  天道系统 — WPS云盘同步 初始化")
    print("=" * 60)
    print(f"  当前项目路径: {PROJECT_ROOT}")
    print()

    print("[1/5] Python 版本")
    check_python()

    print("\n[2/5] 云盘同步 → 依赖检查+安装")
    check_deps()

    print("\n[3/5] 数据目录")
    ensure_dirs()

    print("\n[4/5] 云盘同步 → 路径自动修正")
    sys.path.insert(0, SRC_PATH)
    fix_paths()
    fix_venv_script()
    create_env_file()

    print("\n[5/5] 导入验证")
    # 验证系统真正依赖的分层主包 common.* (P312 修复):
    #   旧写法 `import tiandao` 校验的是空壳命名空间包 src/tiandao(无 __init__.py),
    #   它能被 import 成功却不提供任何能力, 且无 __version__ → 误报"导入失败".
    #   现改为校验真源: 版本号 + 脑区配置加载器.
    try:
        from common.L1_0_definitions.version import VERSION as _V
        print(f"  [OK] 版本真源 common.L1_0_definitions.version = {_V}")
    except Exception as e:
        print(f"  [ERROR] 版本真源导入失败: {e}")
        print(f"  请设置环境变量: set PYTHONPATH={SRC_PATH}")
        return 1

    try:
        from common.L2_0_tools.config.brain_region_loader import (
            BrainRegionConfigLoader,
        )
        _n = len(BrainRegionConfigLoader().load_all_configs())
        print(f"  [OK] 脑区配置加载器就绪 ({_n} 个脑区)")
    except Exception as e:
        print(f"  [ERROR] 脑区配置加载器导入失败: {e}")
        print(f"  请设置环境变量: set PYTHONPATH={SRC_PATH}")
        return 1

    print()
    print("=" * 60)
    print("  ✅ 初始化完成 — WPS云盘同步就绪")
    print("=" * 60)
    print()
    print("  启动命令 (P312 修复: 均指向本项目真实存在的入口):")
    print("    全链启动:   python scripts/start.py            # 唯一启动入口 (30→1)")
    print("    训练/推理:  python main.py                     # 统一启动入口 v2.0")
    print("    诊断检测:   python scripts/start.py diagnose")
    return 0


if __name__ == "__main__":
    sys.exit(main())
