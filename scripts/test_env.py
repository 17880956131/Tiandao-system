# -*- coding: utf-8 -*-
"""环境自检门禁 (test_env.py) — 环境治理统一管理方案 §3.3

五项检查（启动前必跑）:
    [1] 解释器路径 = 项目 .venv（拒绝 PATH 解析劫持）
    [2] 关键包版本 vs requirements/venv_lock.txt
    [3] dist-info METADATA 完整性
    [4] 关键能力可用性（torch / onnxruntime / piper — L8 降级报告）
    [5] 死引用验证报告时效（死路径与死引用专项治理防复发机制 — 报告过期/存在死引用则告警）
    [6] 循环导入验证报告时效（装配深处结构风险专项⑨防复发门禁 — 报告过期/存在真实环则告警）

用法:
    python scripts/test_env.py                # 独立自检（退出码: 0=OK 1=warning 2=critical）
    python scripts/test_env.py --strict       # 任何 warning 视为失败（退出码 1）

作为 start.py 前置门禁: 默认只告警不阻断（L8），strict 模式可阻断。
死引用全量验证命令: .\.venv\Scripts\python.exe scripts\verify_dead_references.py
循环导入全量验证命令: .\.venv\Scripts\python.exe scripts\verify_circular_imports.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
VENV_LOCK = PROJECT_ROOT / "requirements" / "venv_lock.txt"

# 关键能力清单: (名称, 导入名, 是否 critical)
KEY_CAPABILITIES = [
    ("torch", "torch", True),
    ("numpy", "numpy", True),
    ("transformers", "transformers", False),
    ("onnxruntime", "onnxruntime", False),
    ("piper (TTS)", "piper", False),  # P97 第三方 TTS，不可用回退 SAPI5（L8）
]


def _venv_base_python() -> "Path | None":
    """解析 .venv/pyvenv.cfg 的 home，返回其指向的 base python.exe。

    背景：venvlauncher 转发运行后，sys.executable 报的是 base 真实镜像
    （本机 = uv base python），与 .venv\\Scripts\\python.exe 必然不相等，
    但语义等价 —— .venv 只是转发壳，依赖由 pyvenv.cfg home 指向的同一个
    镜像加载。scripts/tiandao_watchdog.ps1 与 start.py 解释器锁都用同一判据，
    这里对齐，避免同一解释器在一处判合法、在另一处判非法。
    """
    cfg = PROJECT_ROOT / ".venv" / "pyvenv.cfg"
    try:
        if not cfg.exists():
            return None
        for raw in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            if raw.strip().lower().startswith("home"):
                _, _, val = raw.partition("=")
                val = val.strip().strip('"')
                if val:
                    cand = Path(val) / "python.exe"
                    if cand.exists():
                        return cand.resolve()
    except Exception:
        return None
    return None


def _check_interpreter() -> tuple[bool, str]:
    """[1] 解释器路径 = 项目 .venv（含 venvlauncher 转发的 base 真身）"""
    exe = Path(sys.executable).resolve()
    if VENV_PY.exists() and exe == VENV_PY.resolve():
        return True, f"解释器 = 项目 .venv ({exe.name}) ✅"
    if str(VENV_PY).lower() in str(exe).lower():
        return True, f"解释器 = 项目 .venv 兼容路径 ({exe}) ✅"

    base_py = _venv_base_python()
    if base_py is not None and exe == base_py:
        return True, (f"解释器 = venv base 真身（pyvenv.cfg home 一致）✅\n"
                      f"  当前: {exe}\n"
                      f"  说明: .venv\\Scripts\\python.exe 是 venvlauncher 转发壳，"
                      f"真身即该镜像；依赖由 _tiandao_venv.pth + sitecustomize.py 固化")

    return False, (f"解释器 ≠ 项目 .venv!\n"
                   f"  当前: {exe}\n"
                   f"  期望: {VENV_PY}\n"
                   f"  也未匹配 pyvenv.cfg home 指向的 base 镜像\n"
                   f"  ⚠️ 可能是 PATH 劫持（如 hermes-agent venv 在 PATH 最前），"
                   f"请用 start.bat/quick_start.bat（已显式绑定 .venv）启动")


def _check_versions() -> tuple[list, list]:
    """[2] 关键包版本 vs venv_lock.txt（返回 (失配列表, 缺失列表)）"""
    import importlib.metadata as md
    mismatched: list = []
    missing: list = []
    if not VENV_LOCK.exists():
        return [], [f"venv_lock.txt 不存在: {VENV_LOCK}"]
    for raw in VENV_LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            continue
        name, _, ver = line.partition("==")
        name = name.strip()
        ver = ver.strip()
        try:
            actual = md.version(name)
        except md.PackageNotFoundError:
            missing.append(f"{name}=={ver} (未安装)")
            continue
        if actual != ver:
            mismatched.append(f"{name}: 锁定 {ver} vs 实际 {actual}")
    return mismatched, missing


def _check_metadata() -> list:
    """[3] dist-info METADATA 完整性"""
    import glob
    bad: list = []
    # 依赖真源在项目 .venv；sys.executable 被 venvlauncher 转发到 base 时，
    # parent.parent 指向 base 安装根（那里只有 pip/setuptools），会"查错目录并假通过"。
    site_pkgs = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
    if not site_pkgs.exists():
        site_pkgs = Path(sys.executable).parent.parent / "Lib" / "site-packages"
    for dist in sorted(glob.glob(str(site_pkgs / "*.dist-info"))):
        if not os.path.exists(os.path.join(dist, "METADATA")):
            bad.append(Path(dist).name)
    return bad


def _check_capabilities() -> list:
    """[4] 关键能力可用性（L8 降级报告，仅 torch/numpy critical）"""
    import importlib
    results: list = []
    for label, mod, critical in KEY_CAPABILITIES:
        try:
            importlib.import_module(mod)
            results.append((label, True, critical))
        except Exception as e:  # noqa: BLE001 — L8 探测失败仅报告
            results.append((label, False, critical))
    return results


def _check_dead_refs() -> tuple[bool, str, str]:
    """[5] 死引用验证报告时效（防复发机制）

    - 报告存在 + 距今 ≤ 3 天 + 代码 critical==0 + doc==0 → ✅
    - 代码 critical > 0 → ❌（加载即炸，必须修）
    - 文档死引用 > 0 → ⚠️（历史设计文档记录的是已迁移/已删模块的旧路径，
      不改写历史文档，故仅告警、不阻塞，strict 亦不判失败）
    - 报告存在但未分类 total>0 → ❌（旧格式报告，须重跑校验脚本）
    - 报告缺失或 > 3 天 → ⚠️ 告警（提示运行全量验证）
    """
    import time as _time
    report_path = PROJECT_ROOT / "data" / "training_cache" / \
        "dead_reference_verify_report.json"
    if not report_path.exists():
        return (False, "缺失",
                "死引用验证报告不存在 — 请运行 "
                "`.\\.venv\\Scripts\\python.exe scripts\\verify_dead_references.py`")
    mtime = report_path.stat().st_mtime
    age_days = (_time.time() - mtime) / 86400.0
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        total = int(data.get("total", 0))
        crit = int(data.get("code_import_critical", 0))
        doc = int(data.get("doc_dead", 0))
    except Exception:
        return (False, "损坏", "死引用验证报告无法解析，请重新运行 verify_dead_references.py")
    if crit > 0:
        return (False, f"发现 {crit} 条代码 critical 死引用",
                "代码级死引用会加载即炸 — 请运行 verify_dead_references.py 查看明细并修复")
    if doc > 0:
        return (False, f"正常(代码 critical=0；文档历史引用 {doc} 条，不阻塞)",
                f"文档死引用 {doc} 条是历史设计文档记录的已迁移/已删模块路径，"
                "不改写历史；明细见报告 issues 字段")
    if total > 0:
        return (False, f"发现 {total} 条死引用",
                "存在死引用 — 请运行 verify_dead_references.py 查看明细并修复")
    if age_days > 3:
        return (False, f"过期(报告 {age_days:.0f} 天前)",
                f"报告已 {age_days:.0f} 天未更新 — 建议重跑 "
                "verify_dead_references.py 全量验证")
    return (True, "正常", f"最近验证 {int(age_days * 24)}h 前，无死引用 ✅")


def _check_circular_imports() -> tuple[bool, str, str]:
    """[6] 循环导入验证报告时效（装配深处结构风险⑨防复发门禁）

    - 报告存在 + 距今 ≤ 3 天 + real_cycles==0 → ✅
    - 报告存在但 real_cycles>0 → ❌（存在真实环，须运行 verify_circular_imports.py 修复）
    - 报告缺失或 > 3 天 → ⚠️ 告警（提示运行全量验证）
    """
    import time as _time
    report_path = PROJECT_ROOT / "data" / "training_cache" / \
        "circular_import_verify_report.json"
    if not report_path.exists():
        return (False, "缺失",
                "循环导入验证报告不存在 — 请运行 "
                "`.\\.venv\\Scripts\\python.exe scripts\\verify_circular_imports.py`")
    mtime = report_path.stat().st_mtime
    age_days = (_time.time() - mtime) / 86400.0
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        real = int(data.get("real_cycles", 0))
    except Exception:
        return (False, "损坏", "循环导入验证报告无法解析，请重新运行 verify_circular_imports.py")
    if real > 0:
        return (False, f"发现 {real} 个真实环",
                "存在循环导入 — 请运行 verify_circular_imports.py 查看明细并修复")
    if age_days > 3:
        return (False, f"过期(报告 {age_days:.0f} 天前)",
                f"报告已 {age_days:.0f} 天未更新 — 建议重跑 "
                "verify_circular_imports.py 全量验证")
    return (True, "正常", f"最近验证 {int(age_days * 24)}h 前，无真实环 ✅")


def run_env_gate(strict: bool = False) -> tuple[bool, list]:
    """执行四项自检，返回 (是否通过, 报告行列表)。

    - critical 失败（解释器非 .venv + torch/numpy 缺失）→ 不通过
    - strict=True 时任何 warning 均不通过
    """
    report: list = []
    ok = True

    # [1] 解释器
    interp_ok, interp_msg = _check_interpreter()
    report.append(f"[1] 解释器: {'✅' if interp_ok else '❌'} {interp_msg}")
    if not interp_ok:
        ok = False  # 解释器错误恒视为 critical（路径/版本错一切皆错）

    # [2] 版本
    mismatched, missing = _check_versions()
    if mismatched or missing:
        for m in mismatched:
            report.append(f"[2] 版本失配 ⚠️ {m}")
        for m in missing:
            report.append(f"[2] 锁定包缺失 ⚠️ {m}")
        if strict:
            ok = False
    else:
        report.append("[2] 版本: 与 venv_lock.txt 一致 ✅")

    # [3] METADATA
    bad = _check_metadata()
    if bad:
        report.append(f"[3] METADATA 缺失 ⚠️ {len(bad)} 个: {', '.join(bad[:5])}"
                      + (" ..." if len(bad) > 5 else ""))
        if strict:
            ok = False
    else:
        report.append("[3] METADATA: 完整 ✅")

    # [4] 能力
    for label, available, critical in _check_capabilities():
        if available:
            report.append(f"[4] {label}: 可用 ✅")
        elif critical:
            report.append(f"[4] {label}: 缺失 ❌（critical）")
            ok = False
        else:
            report.append(f"[4] {label}: 不可用 ⚠️（L8 降级，回退路径预期）")

    # [5] 死引用验证报告时效（防复发机制）
    dr_ok, dr_status, dr_msg = _check_dead_refs()
    report.append(f"[5] 死引用: {'✅' if dr_ok else '⚠️' if ('正常' in dr_status or '过期' in dr_status) else '❌'} "
                  f"{dr_status}")
    if not dr_ok:
        report.append(f"      {dr_msg}")
        if strict and "正常" not in dr_status:
            ok = False

    # [6] 循环导入验证报告时效（装配深处结构风险⑨防复发门禁）
    ci_ok, ci_status, ci_msg = _check_circular_imports()
    report.append(f"[6] 循环导入: {'✅' if ci_ok else '⚠️' if ('正常' in ci_status or '过期' in ci_status) else '❌'} "
                  f"{ci_status}")
    if not ci_ok:
        report.append(f"      {ci_msg}")
        if strict and "正常" not in ci_status:
            ok = False

    return ok, report


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    passed, lines = run_env_gate(strict=strict)
    print("=" * 56)
    print("  环境自检门禁 (test_env.py)")
    print("=" * 56)
    for line in lines:
        print(" ", line)
    print("-" * 56)
    if passed:
        print("  结果: ✅ 通过")
        sys.exit(0)
    print("  结果: ❌ 未通过" + ("（strict）" if strict else " — 见上方 ⚠️/❌ 项"))
    sys.exit(2 if not strict else 1)
