"""
路径健康检查模块
================

系统启动和模块初始化时强制执行的路径检查。
遵循 PATH_HEALTH_CHECK_SPEC.md 规范。

分级:
    L1 - 核心路径（失败即退出）
    L2 - 配置文件（失败即退出）
    L3 - 权重数据（失败告警，可降级）
    L4 - 可选数据（仅信息展示）
"""

from __future__ import annotations

import os
import time
import yaml
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger("PathHealthCheck")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    """单项检查结果"""
    name: str
    level: str          # L1 / L2 / L3 / L4
    passed: bool
    path: str
    message: str
    severity: str = "info"   # critical / warning / info

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"[{self.level}] {status:>4} | {self.name:<35} | {self.message}"


@dataclass
class HealthReportPathHealthCheck:
    """完整检查报告"""
    results: List[CheckResult] = field(default_factory=list)
    started_at: float = 0.0
    finished_at: float = 0.0

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @property
    def duration_ms(self) -> float:
        return (self.finished_at - self.started_at) * 1000

    def failed_items(self, min_level: str = "L3") -> List[CheckResult]:
        level_order = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}
        min_idx = level_order.get(min_level, 2)
        return [
            r for r in self.results
            if not r.passed and level_order.get(r.level, 99) <= min_idx
        ]

    def summary(self) -> str:
        lines = []
        lines.append("=" * 70)
        lines.append("路径健康检查报告")
        lines.append("=" * 70)
        lines.append(f"  总检查项: {self.total}")
        lines.append(f"  通过:     {self.passed}")
        lines.append(f"  失败:     {self.failed}")
        lines.append(f"  耗时:     {self.duration_ms:.1f} ms")
        lines.append("")
        lines.append("-" * 70)
        lines.append("详细结果:")
        lines.append("-" * 70)
        for r in self.results:
            lines.append(f"  {r}")
        lines.append("-" * 70)
        failed_l1l2 = self.failed_items(min_level="L2")
        if failed_l1l2:
            lines.append(f"  ⚠  L1/L2 关键路径有 {len(failed_l1l2)} 项失败，系统可能无法正常运行")
        else:
            lines.append("  ✓  L1/L2 关键路径全部通过")
        lines.append("=" * 70)
        return "\n".join(lines)


# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class PathHealthError(RuntimeError):
    """路径健康检查失败异常"""
    pass


# ---------------------------------------------------------------------------
# 检查器
# ---------------------------------------------------------------------------

class PathHealthChecker:
    """路径健康检查器"""

    def __init__(self, project_root: Optional[Path] = None):
        self._root = project_root or PROJECT_ROOT
        self._report: Optional[HealthReportPathHealthCheck] = None

    # ---- 全量入口 ----

    def check_all(self, level: str = "L3") -> HealthReportPathHealthCheck:
        """执行完整检查

        Args:
            level: 检查深度 L1 / L2 / L3 / L4
        """
        report = HealthReportPathHealthCheck(started_at=time.time())
        level_order = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}
        target = level_order.get(level, 2)

        report.results.extend(self.check_L1_core())
        if target >= 1:
            report.results.extend(self.check_L2_configs())
        if target >= 2:
            report.results.extend(self.check_L3_weights())
        if target >= 3:
            report.results.extend(self.check_L4_optional())

        report.finished_at = time.time()
        self._report = report
        return report

    def assert_L1_L2(self) -> None:
        """断言 L1+L2 全部通过，失败抛出 PathHealthError"""
        report = self.check_all(level="L2")
        failed = report.failed_items(min_level="L2")
        if failed:
            details = "\n".join(f"  - {r.name}: {r.message}" for r in failed)
            raise PathHealthError(
                f"路径健康检查失败（{len(failed)} 项 L1/L2 未通过）:\n{details}"
            )
        logger.info("L1/L2 路径健康检查通过 (%d 项)", report.passed)

    # ---- L1 核心路径 ----

    def check_L1_core(self) -> List[CheckResult]:
        """L1: 核心路径检查"""
        results = []
        root = self._root

        # 项目根目录
        results.append(self._check_dir(
            "项目根目录", "L1", root,
            expected_subdirs=["src", "configs"]
        ))

        # 配置目录
        results.append(self._check_dir(
            "配置目录 (configs/)", "L1", root / "configs"
        ))

        # 源码目录
        results.append(self._check_dir(
            "源码目录 (src/)", "L1", root / "src"
        ))

        # 数据根目录
        results.append(self._check_dir(
            "数据根目录 (data/)", "L1", root / "data"
        ))

        return results

    # ---- L2 配置文件 ----

    def check_L2_configs(self) -> List[CheckResult]:
        """L2: 配置文件检查"""
        results = []
        cfg_dir = self._root / "configs"

        config_files = [
            ("系统配置", "system.yaml", ["orchestrator", "server"]),
            ("推理配置", "reasoner.yaml", ["reasoner"]),
            ("权重注册表", "weight_registry.yaml", ["models"]),
            ("路径注册表", "path_registry.yaml", ["paths"]),
            ("模块集成配置", "module_integration.yaml", ["version"]),
            ("依赖注册表", "dependency_registry.yaml", []),  # 可选
            ("统一训练配置", "unified_training.yaml", ["phases"]),  # 可选
        ]

        # [P327] 已迁入子目录的配置 → 路由键（优先走路由表定位）
        _routed = {
            "system.yaml": "system",
            "dependency_registry.yaml": "dependency_registry",
            "weight_registry.yaml": "weight_registry",
            "unified_training.yaml": "unified_training",
            "reasoner.yaml": "reasoner",
            "module_integration.yaml": "module_integration",
            "path_registry.yaml": "path_registry",
        }

        for name, filename, required_keys in config_files:
            path = None
            route_name = _routed.get(filename)
            if route_name:
                try:
                    from common.L3_0_base.config.config_router import get_config_path
                    routed = get_config_path(route_name, required=False)
                    if routed:
                        path = Path(routed)
                except Exception:  # noqa: BLE001 — L8
                    path = None
            if not path:
                path = cfg_dir / filename
            result = self._check_yaml(name, "L2", path, required_keys)
            # 可选配置文件失败降级为 warning
            if not result.passed and not required_keys:
                result.severity = "warning"
                result.level = "L3"
            results.append(result)

        return results

    # ---- L3 权重数据 ----

    def check_L3_weights(self) -> List[CheckResult]:
        """L3: 权重数据检查"""
        results = []
        data_dir = self._root / "data"

        # 权重根目录
        results.append(self._check_dir(
            "权重根目录", "L3", data_dir / "weights", severity="warning"
        ))

        # 检查点目录
        results.append(self._check_dir(
            "检查点目录", "L3", data_dir / "checkpoints",
            file_suffix=".pt", min_files=1, severity="warning"
        ))

        # 主模型权重（通过 WeightRegistry 查找）
        results.append(self._check_weight_registry_model(
            "主模型权重 (self_assembling_model)",
            "self_assembling_model"
        ))

        # 词表（[P494] tokenizer 已弃用 unified_vocab.json 改用 char 表 → L3 检查过时，降 L4 仅信息）
        results.append(self._check_file(
            "统一词表", "L4", data_dir / "vocab" / "unified_vocab.json",
            severity="info"
        ))

        # 嵌入矩阵（[P494] 预训练嵌入为可选读（dynamic.py），未生成正常 → 降 L4 仅信息）
        results.append(self._check_file(
            "预训练嵌入", "L4", data_dir / "embeddings" / "emb_pretrained.npy",
            severity="info"
        ))

        return results

    # ---- L4 可选数据 ----

    def check_L4_optional(self) -> List[CheckResult]:
        """L4: 可选数据检查（仅信息展示）"""
        results = []
        data_dir = self._root / "data"

        optional_items = [
            ("知识图谱", data_dir / "knowledge" / "knowledge_graph.json"),
            ("trunk 记忆", data_dir / "memory" / "trunk_memories.json"),
            ("自演化训练日志", data_dir / "self_evolving" / "training_log.jsonl"),
            ("记忆归档目录", data_dir / "memory_archive"),
            ("连续性快照", data_dir / "continuity" / "snapshots"),
            ("视觉感知权重", data_dir / "weights" / "modal_vision"),
            ("音频感知权重", data_dir / "weights" / "modal_audio"),
            ("黄金基线", data_dir / "golden_baselines"),
            ("环境草图", data_dir / "environment_sketches"),
            ("考试报告", data_dir / "exam_reports"),
        ]

        for name, path in optional_items:
            if path.suffix:  # 文件
                results.append(self._check_file(name, "L4", path, severity="info"))
            else:  # 目录
                results.append(self._check_dir(name, "L4", path, severity="info"))

        return results

    # ---- 内部辅助 ----

    def _check_dir(self, name: str, level: str, path: Path,
                   expected_subdirs: Optional[List[str]] = None,
                   file_suffix: Optional[str] = None,
                   min_files: int = 0,
                   severity: str = "critical") -> CheckResult:
        """检查目录是否存在（及可选的子目录/文件条件）"""
        sp = str(path)
        if not path.exists():
            return CheckResult(name, level, False, sp, f"目录不存在: {sp}", severity)
        if not path.is_dir():
            return CheckResult(name, level, False, sp, f"不是目录: {sp}", severity)
        if not os.access(path, os.R_OK):
            return CheckResult(name, level, False, sp, f"不可读: {sp}", severity)

        # 检查预期子目录
        if expected_subdirs:
            missing = [d for d in expected_subdirs if not (path / d).exists()]
            if missing:
                return CheckResult(
                    name, level, False, sp,
                    f"缺少子目录: {missing}", severity
                )

        # 检查文件数量
        if file_suffix:
            files = list(path.glob(f"*{file_suffix}"))
            if len(files) < min_files:
                return CheckResult(
                    name, level, False, sp,
                    f"至少需要 {min_files} 个 {file_suffix} 文件，实际 {len(files)} 个",
                    severity
                )

        n_items = len(list(path.iterdir()))
        return CheckResult(name, level, True, sp, f"正常 ({n_items} 项)", "info")

    def _check_file(self, name: str, level: str, path: Path,
                    severity: str = "critical") -> CheckResult:
        """检查文件是否存在且可读"""
        sp = str(path)
        if not path.exists():
            return CheckResult(name, level, False, sp, f"文件不存在: {sp}", severity)
        if not path.is_file():
            return CheckResult(name, level, False, sp, f"不是文件: {sp}", severity)
        if not os.access(path, os.R_OK):
            return CheckResult(name, level, False, sp, f"不可读: {sp}", severity)
        size_kb = path.stat().st_size / 1024
        return CheckResult(name, level, True, sp, f"正常 ({size_kb:.1f} KB)", "info")

    def _check_yaml(self, name: str, level: str, path: Path,
                    required_keys: List[str]) -> CheckResult:
        """检查 YAML 文件存在、可解析、含必要 key"""
        file_result = self._check_file(name, level, path)
        if not file_result.passed:
            return file_result

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            return CheckResult(
                name, level, False, str(path),
                f"YAML 解析失败: {e}", "critical"
            )
        except Exception as e:
            return CheckResult(
                name, level, False, str(path),
                f"读取失败: {e}", "critical"
            )

        if data is None:
            return CheckResult(
                name, level, False, str(path),
                "YAML 文件为空或内容为 null", "critical"
            )

        # 检查必要 key
        if required_keys and isinstance(data, dict):
            missing = [k for k in required_keys if k not in data]
            if missing:
                return CheckResult(
                    name, level, False, str(path),
                    f"缺少必要配置节点: {missing}", "critical"
                )

        top_keys = list(data.keys())[:5] if isinstance(data, dict) else []
        return CheckResult(
            name, level, True, str(path),
            f"可解析, 顶层节点: {top_keys}", "info"
        )

    def _check_weight_registry_model(self, name: str, model_key: str) -> CheckResult:
        """通过 WeightRegistry 检查某个模型权重是否存在"""
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            wr = WeightRegistry()
            wr.load()
            has = wr.has_weights(model_key)
            if has:
                meta = wr.get_weight_meta(model_key) or {}
                weight_path = meta.get("path", "unknown")
                step = meta.get("step", "?")
                return CheckResult(
                    name, "L3", True, weight_path,
                    f"已注册, step={step}", "info"
                )
            else:
                return CheckResult(
                    name, "L3", False, f"weight_registry://{model_key}",
                    "WeightRegistry 中找不到匹配的权重文件", "warning"
                )
        except Exception as e:
            return CheckResult(
                name, "L3", False, f"weight_registry://{model_key}",
                f"检查失败: {e}", "warning"
            )


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def run_health_check(level: str = "L3", verbose: bool = True) -> HealthReportPathHealthCheck:
    """运行路径健康检查（便捷函数）"""
    checker = PathHealthChecker()
    report = checker.check_all(level=level)
    if verbose:
        print(report.summary())
    return report


def assert_path_health() -> None:
    """断言 L1+L2 路径健康，失败直接抛异常"""
    checker = PathHealthChecker()
    checker.assert_L1_L2()


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="路径健康检查")
    parser.add_argument("--level", default="L3",
                        choices=["L1", "L2", "L3", "L4"],
                        help="检查深度 (默认: L3)")
    parser.add_argument("--category", default=None,
                        help="只检查特定类别: core / configs / weights / optional")
    parser.add_argument("--json", default=None, help="输出 JSON 报告到文件")
    parser.add_argument("--quiet", action="store_true", help="静默模式，只输出摘要")
    args = parser.parse_args()

    checker = PathHealthChecker()

    if args.category:
        category_map = {
            "core": checker.check_L1_core,
            "configs": checker.check_L2_configs,
            "weights": checker.check_L3_weights,
            "optional": checker.check_L4_optional,
        }
        fn = category_map.get(args.category)
        if not fn:
            print(f"未知类别: {args.category}")
            return 1
        report = HealthReportPathHealthCheck(started_at=time.time())
        report.results = fn()
        report.finished_at = time.time()
    else:
        report = checker.check_all(level=args.level)

    if not args.quiet:
        print(report.summary())
    else:
        failed_l1l2 = report.failed_items(min_level="L2")
        print(f"路径健康: {report.passed}/{report.total} 通过"
              f"{' (警告: L1/L2 有失败!)' if failed_l1l2 else ''}")

    if args.json:
        import json
        data = {
            "total": report.total,
            "passed": report.passed,
            "failed": report.failed,
            "duration_ms": report.duration_ms,
            "results": [
                {
                    "name": r.name,
                    "level": r.level,
                    "passed": r.passed,
                    "path": r.path,
                    "message": r.message,
                    "severity": r.severity,
                }
                for r in report.results
            ]
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 报告已写入: {args.json}")

    # L1/L2 失败则返回非零退出码
    failed_l1l2 = report.failed_items(min_level="L2")
    return 1 if failed_l1l2 else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
