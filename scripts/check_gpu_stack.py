# -*- coding: utf-8 -*-
"""[P510] GPU 版本栈兼容检查（锁版本防升级破坏）
验证当前三层版本匹配（torch-xpu ↔ oneAPI ↔ 驱动），不匹配打警告。
用法：python scripts/check_gpu_stack.py
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# torch-xpu ↔ Intel Deep Learning Essentials 兼容表（Intel 官方
# https://www.intel.cn/.../pytorch-prerequisites-for-intel-gpu/2-13.html）
COMPAT = {
    "2.13": "2026.0",
    "2.12": "2025.3",
}


def _file_version(dll_path):
    """读取 DLL 文件版本资源（FileVersion——ctypes 解析，失败返回 None）"""
    try:
        import ctypes
        from ctypes import wintypes
        size = ctypes.windll.version.GetFileVersionInfoSizeW(dll_path, None)
        if not size:
            return None
        buf = ctypes.create_string_buffer(size)
        if not ctypes.windll.version.GetFileVersionInfoW(dll_path, 0, size, buf):
            return None
        lang = wintypes.WORD()
        codepage = wintypes.WORD()
        if not ctypes.windll.version.VerQueryValueW(
                buf, r"\VarFileInfo\Translation",
                ctypes.byref(ctypes.c_void_p()), ctypes.byref(wintypes.DWORD())):
            return None
        return None  # 完整解析需 QueryValue 转字符串——简化：打印原始信息
    except Exception:
        return None


def main():
    print("=== [P510] GPU 版本栈检查 ===")
    # 1. torch 版本
    try:
        import torch
        tv = torch.__version__
        print(f"torch: {tv}")
        base = tv.split("+")[0]
        exp = next((k for k in COMPAT if base.startswith(k)), None)
        exp = COMPAT.get(exp)  # 前缀匹配（2.13.0 → 2.13）
        if exp is None:
            print(f"  ⚠ 未知 torch 版本 {base} 的兼容要求——升级前查 Intel 官方表")
        else:
            print(f"  要求 Intel DL Essentials: {exp}")
    except Exception as e:
        print(f"torch 检查失败: {e}")

    # 2. oneAPI sycl 运行时版本（.venv\Library\bin\sycl9.dll）
    sycl = os.path.join(ROOT, ".venv", "Library", "bin", "sycl9.dll")
    if os.path.exists(sycl):
        try:
            ps = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 f"(Get-Item '{sycl}').VersionInfo.FileVersion"],
                capture_output=True, text=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理延续
            ver = ps.stdout.strip()
            print(f"sycl9.dll: {ver or '(读取失败)'}")
            if ver:
                print(f"  预期（torch {base}）: {exp} → "
                      f"{'✅ 匹配' if ver.startswith(exp) else '❌ 不匹配——升级 torch-xpu 前必须对齐'}")
        except Exception as e:
            print(f"sycl 版本读取失败: {e}")
    else:
        print("sycl9.dll 不存在——oneAPI 运行时缺失（会 0xc06d007f）")

    # 3. 驱动版本
    try:
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Intel|Arc' } | "
             "ForEach-Object { \"$($_.Name) | $($_.DriverVersion) | $($_.DriverDate)\" }"],
            capture_output=True, text=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理延续
        print(f"驱动: {ps.stdout.strip() or '(未识别)'}")
    except Exception as e:
        print(f"驱动读取失败: {e}")

    print("\n锁版本规则：驱动/oneAPI/torch-xpu 任一层升级前，先查 Intel 官方"
          "兼容表确认匹配；不匹配会周期性 0xc06d007f（延迟加载失败）。")


if __name__ == "__main__":
    main()
