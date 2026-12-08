# -*- coding: utf-8 -*-
"""
Tiandao PreFlight — 启动前全量自动校验

在 SystemOrchestrator 启动前运行，扫描并修复以下问题:
  1. 语法错误 — 编译所有 .py 文件
  2. 依赖顺序 — PhaseTopology 自动排序
  3. 配置完整性 — YAML 子文件引用检查
  4. 访问合规 — 检测绕过订阅管道的直接 API 调用
  5. 文件规范 — 超限 / 缺 __init__.py

解决用户的核心诉求:
  "为什么还是产生了这种问题" → 因为之前没有自动预防机制
  "究竟该如何设计规则" → PreFlight = 规则引擎, 启动前强制执行

用法:
  python -m tiandao.L5_0_core.runtime.preflight    # 独立运行
  在 start.py 中: preflight.run()     # 启动前自动执行
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple

_logger = get_logger("preflight")


class PreFlightCheck(BaseModule):
    """单次检查结果"""

    def __init__(self, name: str):
        self.name = name
        self.passed = True
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.fixes: List[str] = []

    def fail(self, msg: str, fix: str = ""):
        self.passed = False
        self.errors.append(msg)
        if fix:
            self.fixes.append(fix)


class PreFlight(BaseModule):
    """启动前全量扫描与自动修复"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = str(Path(__file__).resolve().parent.parent.parent.parent)
        self.root = project_root
        self.src_dir = os.path.join(self.root, "src", "tiandao")
        self.cfg_dir = os.path.join(self.root, "configs")
        self.checks: List[PreFlightCheck] = []

    def run(self, auto_fix: bool = True) -> PreFlightCheck:
        """执行全部检查"""
        check = PreFlightCheck("preflight")

        self._check_syntax(check, auto_fix)
        self._check_phase_order(check, auto_fix)
        self._check_config_references(check, auto_fix)
        self._check_access_compliance(check, auto_fix)
        self._check_file_standards(check, auto_fix)
        self._check_component_signatures(check, auto_fix)

        # 报告
        total_errs = len(check.errors)
        if total_errs == 0:
            _logger.info("[PreFlight] ✅ 全部检查通过 (%d项)", len(self.checks))
        else:
            _logger.warning("[PreFlight] ❌ %d 项检查发现问题", total_errs)
            for e in check.errors[:5]:
                _logger.warning("  - %s", e)
        return check

    # ── 1. 语法检查 ──

    def _check_syntax(self, check: PreFlightCheck, auto_fix: bool):
        import py_compile

        failed = 0
        for root, dirs, files in os.walk(self.src_dir):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for fname in files:
                if not fname.endswith('.py'): continue
                fpath = os.path.join(root, fname)
                try:
                    py_compile.compile(fpath, doraise=True)
                except py_compile.PyCompileError as e:
                    failed += 1
                    rel = os.path.relpath(fpath, self.src_dir)
                    check.fail(f"语法错误: {rel}: {e}")

        if failed == 0:
            check.errors.clear()  # remove any failed items
        else:
            _logger.warning("[PreFlight] %d 个文件有语法错误", failed)

    # ── 2. Phase 顺序 ──

    def _check_phase_order(self, check: PreFlightCheck, auto_fix: bool):
        try:
            from common.L5_2_services.runtime.phase_topology import compute_phase_order

            order = compute_phase_order()
            si = order.index("subscription_bridge") if "subscription_bridge" in order else -1
            ti = order.index("training_start") if "training_start" in order else -1

            if si >= 0 and ti >= 0 and si > ti:
                check.fail(
                    f"Phase 顺序错误: subscription_bridge({si}) > training_start({ti})",
                    "已通过 compute_phase_order() 自动修正"
                )
        except Exception as e:
            check.fail(f"Phase 拓扑排序失败: {e}")

    # ── 3. 配置引用 ──

    def _check_config_references(self, check: PreFlightCheck, auto_fix: bool):
        try:
            import json, yaml

            system_config = os.path.join(self.cfg_dir, "tiandao_system.json")
            if not os.path.exists(system_config):
                check.fail("主配置文件不存在: configs/tiandao_system.json")
                return

            with open(system_config) as f:
                data = json.load(f)
            imports = data.get("imports", {})

            missing = []
            for name, path in imports.items():
                if name.startswith('_'): continue  # skip metadata keys
                if isinstance(path, str):
                    full = os.path.join(self.root, path)
                    if not os.path.exists(full):
                        missing.append(f"{name} → {path}")

            if missing:
                check.fail(
                    f"{len(missing)} 个子配置文件缺失: {', '.join(missing[:3])}"
                )
        except Exception as e:
            check.fail(f"配置检查失败: {e}")

    # ── 4. 访问合规 ──

    def _check_access_compliance(self, check: PreFlightCheck, auto_fix: bool):
        import re

        violations = []
        for root, dirs, files in os.walk(self.src_dir):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for fname in files:
                if not fname.endswith('.py'): continue
                if 'access_guard' in fname: continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                except Exception:
                    continue

                # 检测: 直接调用 pool.get_latest 但没有引用 access_guard
                if 'pool.get_latest' in content and 'get_sensor_data' not in content:
                    rel = os.path.relpath(fpath, self.src_dir)
                    violations.append(rel)

        if violations:
            check.fail(
                f"{len(violations)} 个文件绕过订阅管道: {', '.join(violations[:3])}"
            )

    # ── 5. 文件规范 ──

    def _check_file_standards(self, check: PreFlightCheck, auto_fix: bool):
        # 超限文件
        oversized = []
        for root, dirs, files in os.walk(self.src_dir):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for fname in files:
                if not fname.endswith('.py'): continue
                fpath = os.path.join(root, fname)
                with open(fpath, encoding='utf-8', errors='ignore') as f:
                    lc = sum(1 for _ in f)
                if lc > 1050:  # 5% tolerance over 1000-line guideline
                    rel = os.path.relpath(fpath, self.src_dir)
                    oversized.append(f"{rel} ({lc}L)")

        if oversized:
            check.fail(f"{len(oversized)} 个文件超过1000行: {', '.join(oversized[:3])}")

        # 缺失 __init__.py
        missing_init = []
        for root, dirs, files in os.walk(self.src_dir):
            dirs[:] = [d for d in dirs if d != '__pycache__' and not d.startswith('.')]
            if root == self.src_dir:
                continue
            has_py = any(f.endswith('.py') for f in files if f != '__init__.py')
            has_init = '__init__.py' in files
            if has_py and not has_init:
                rel = os.path.relpath(root, self.src_dir)
                missing_init.append(rel)
                if auto_fix:
                    with open(os.path.join(root, '__init__.py'), 'w') as f:
                        f.write(f"# {os.path.basename(root)} package\n")

        if missing_init:
            action = "(已自动创建)" if auto_fix else ""
            check.fail(f"{len(missing_init)} 目录缺__init__.py {action}: {', '.join(missing_init[:3])}")

    # ── 6. @component 签名一致性 ──

    def _check_component_signatures(self, check: PreFlightCheck, auto_fix: bool):
        """检查 @component requires 名与 __init__ 参数名一致性"""
        import re

        mismatches = []
        for root, dirs, files in os.walk(self.src_dir):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for fname in files:
                if not fname.endswith('.py'): continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                except Exception:
                    continue

                # 找 @component(requires=[...])
                for m in re.finditer(
                    r'@component\(.*?requires\s*=\s*\[(.*?)\]',
                    content, re.DOTALL
                ):
                    reqs_raw = m.group(1)
                    reqs = [r.strip().strip('"').strip("'") for r in reqs_raw.split(',') if r.strip()]
                    if not reqs or reqs == ['']:
                        continue

                    # 找紧随其后的 class.__init__
                    after_decorator = content[m.end():]
                    init_match = re.search(r'class\s+\w+.*?\n\s+def\s+__init__\s*\((.*?)\)',
                                          after_decorator, re.DOTALL)
                    if not init_match:
                        continue

                    init_params = init_match.group(1)
                    param_names = re.findall(r'(\w+)\s*[:=]', init_params)
                    param_names = [p for p in param_names if p != 'self']

                    # 检查每个 requires 是否在 __init__ 参数中
                    for req in reqs:
                        if req == '*': continue
                        req_clean = req.lower().replace('_', '')
                        found = any(
                            p.lower().replace('_', '') == req_clean or
                            req_clean in p.lower().replace('_', '') or
                            p.lower().replace('_', '') in req_clean
                            for p in param_names
                        )
                        if not found:
                            cls_name = re.search(r'class\s+(\w+)', after_decorator)
                            cls = cls_name.group(1) if cls_name else '?'
                            rel = os.path.relpath(fpath, self.src_dir)
                            mismatches.append(
                                f"{rel}: {cls} requires='{req}' but __init__({', '.join(param_names[:4])}) "
                                f"→ 运行时会 FAIL (auto_wire 可修正但 body 可能仍有旧变量名)"
                            )

        if mismatches:
            check.fail(
                f"{len(mismatches)} 个组件 requires 名与 __init__ 参数名不一致:\n  "
                + '\n  '.join(mismatches[:5])
            )


def run_preflight(project_root: str = None, auto_fix: bool = True) -> PreFlightCheck:
    """便捷入口: 运行启动前校验"""
    pf = PreFlight(project_root=project_root)
    return pf.run(auto_fix=auto_fix)


__all__ = ["PreFlight", "PreFlightCheck", "run_preflight"]
