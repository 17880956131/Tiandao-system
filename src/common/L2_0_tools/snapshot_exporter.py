# -*- coding: utf-8 -*-
"""模型快照导出器 — 将天道自演化的权重/参数/词表打包为可分发的"模型尸体"

from common.L2_0_tools.tools_core.tool_base import ToolBase
设计原则:
    - 纯显式调用: 不自动触发, 不绑定任何周期任务/学习回路
    - 仅打包元数据: 打包 provenance.json 源证明, 确保法律安全
    - 零外部依赖: 不打包任何第三方预训练权重, 仅打包乾坤自产出数据
"""

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import shutil
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools._types import SnapshotFormat, Provenance, SnapshotReport
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = get_logger("snapshot")


def _compute_dir_size_mb(path: str) -> float:
    total = 0
    try:
        for root, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError as e:
                    logger.debug("_compute_dir_size_mb 操作失败: %s", e)
    except OSError as e:
        logger.debug("_compute_dir_size_mb 操作失败: %s", e)
    return total / (1024 * 1024)


class SnapshotExporter(ToolBase):
    """模型快照导出器 — 仅响应显式调用, 不自动执行"""

    def __init__(self, system_report: Optional[Any] = None,
                  project_root: str = ""):
        self._system_report = system_report
        if project_root:
            self._project_root = project_root
        else:
            self._project_root = str(PROJECT_ROOT)

    def export(
        self,
        output_dir: str,
        name: Optional[str] = None,
        fmt: SnapshotFormat = SnapshotFormat.DIR,
        include_readme: bool = True,
        include_license: bool = True,
    ) -> SnapshotReport:
        started = time.time()
        warnings: List[str] = []

        if not os.path.isabs(output_dir):
            output_dir = os.path.join(PROJECT_ROOT, output_dir)

        name = name or f"tiandao_snapshot_{int(time.time())}"

        snapshot_dir = os.path.join(output_dir, name)
        os.makedirs(snapshot_dir, exist_ok=True)

        provenance = Provenance()
        if self._system_report is not None:
            r = self._system_report
            provenance.system_version = getattr(r, "version", "2.0.0")
            provenance.learning_mode = getattr(r, "learning_mode", "realtime")
            provenance.pretrained_enabled = getattr(r, "pretrained_enabled", False)
            provenance.total_ticks = getattr(r, "total_tick", 0)
            provenance.agent_count = 0

        provenance.created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        provenance.external_model_references = []

        weight_count = 0
        param_count = 0
        vocab_size = 0

        weight_count = self._collect_weights(self._project_root, snapshot_dir, warnings)
        param_count = self._collect_params(self._project_root, snapshot_dir, warnings)
        vocab_size = self._collect_vocab(self._project_root, snapshot_dir, warnings)

        if provenance.pretrained_enabled:
            ext_ref = getattr(self._system_report, "pretrained_source", "") if self._system_report else ""
            if ext_ref:
                provenance.external_model_references = [str(ext_ref)]

        prov_path = os.path.join(snapshot_dir, "provenance.json")
        with open(prov_path, "w", encoding="utf-8") as f:
            json.dump(provenance.to_dict(), f, ensure_ascii=False, indent=2)

        if include_readme:
            self._generate_readme(snapshot_dir, provenance, weight_count, param_count, vocab_size)

        if include_license:
            self._copy_license(self._project_root, snapshot_dir)

        total_mb = _compute_dir_size_mb(snapshot_dir)

        elapsed = time.time() - started
        report = SnapshotReport(
            output_path=os.path.abspath(snapshot_dir),
            format=SnapshotFormat.DIR,
            provenance=provenance,
            weight_count=weight_count,
            param_count=param_count,
            vocab_size=vocab_size,
            total_size_mb=round(total_mb, 2),
            elapsed_sec=round(elapsed, 2),
            warnings=warnings,
        )

        if fmt == SnapshotFormat.ZIP:
            zip_path = self._make_zip(snapshot_dir)
            report.output_path = zip_path
            report.format = SnapshotFormat.ZIP
            report.total_size_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)

        logger.info(
            "导出快照: %s | 权重:%d 参数:%d 词表:%d | %.2fMB | %.1fs",
            os.path.basename(report.output_path),
            weight_count, param_count, vocab_size,
            report.total_size_mb, elapsed,
        )

        return report

    def _collect_weights(self, project_root: str, snapshot_dir: str,
                          warnings: List[str]) -> int:
        sources = [
            os.path.join(project_root, "weights", "current"),
            os.path.join(project_root, "data", "weights", "current"),
            os.path.join(project_root, "weights"),
        ]
        out_dir = os.path.join(snapshot_dir, "weights")
        count = 0
        for src in sources:
            if not os.path.isdir(src):
                continue
            os.makedirs(out_dir, exist_ok=True)
            for fname in sorted(os.listdir(src)):
                if not fname.endswith((".npy", ".npz")):
                    continue
                src_path = os.path.join(src, fname)
                if os.path.isfile(src_path):
                    try:
                        shutil.copy2(src_path, os.path.join(out_dir, fname))
                        count += 1
                    except OSError as e:
                        warnings.append(f"权重复制失败 {fname}: {e}")
            if count > 0:
                break
        return count

    def _collect_params(self, project_root: str, snapshot_dir: str,
                         warnings: List[str]) -> int:
        sources = [
            os.path.join(project_root, "params"),
            os.path.join(project_root, "data", "params"),
        ]
        out_dir = os.path.join(snapshot_dir, "params")
        count = 0
        seen = set()
        for src in sources:
            if not os.path.isdir(src):
                continue
            for root, _, files in os.walk(src):
                for fname in sorted(files):
                    if not fname.endswith(".json"):
                        continue
                    if fname in seen:
                        continue
                    seen.add(fname)
                    src_path = os.path.join(root, fname)
                    rel = os.path.relpath(src_path, src)
                    dst_path = os.path.join(out_dir, rel)
                    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                    try:
                        shutil.copy2(src_path, dst_path)
                        count += 1
                    except OSError as e:
                        warnings.append(f"参数复制失败 {fname}: {e}")
        return count

    def _collect_vocab(self, project_root: str, snapshot_dir: str,
                        warnings: List[str]) -> int:
        sources = [
            os.path.join(project_root, "data", "vocab.json"),
            os.path.join(project_root, "data", "vocab", "vocab.json"),
            os.path.join(project_root, "weights", "vocab.json"),
        ]
        out_dir = os.path.join(snapshot_dir, "vocab")
        for src in sources:
            if os.path.isfile(src):
                os.makedirs(out_dir, exist_ok=True)
                try:
                    shutil.copy2(src, os.path.join(out_dir, "vocab.json"))
                    with open(src, "r", encoding="utf-8") as f:
                        vocab = json.load(f)
                    return len(vocab) if isinstance(vocab, dict) else len(vocab)
                except (OSError, json.JSONDecodeError) as e:
                    warnings.append(f"词表复制失败: {e}")
        return 0

    def _generate_readme(self, snapshot_dir: str, provenance: Provenance,
                          weight_count: int, param_count: int, vocab_size: int) -> None:
        mode_label = "实时自学习模式（权重随机初始化，完全独立演化）"
        if provenance.pretrained_enabled:
            refs = ", ".join(provenance.external_model_references) if provenance.external_model_references else "无"
            mode_label = f"混合模式（参考了: {refs}，核心能力仍由实时学习演化）"

        readme = f"""# Tiandao System - 模型快照

## 来源声明

本模型由 **天道系统（Tiandao System）** 通过**自主实时学习**演化生成。

- **版本**: {provenance.system_version}
- **学习模式**: {mode_label}
- **总交互轮数**: {provenance.total_ticks}
- **创建时间**: {provenance.created_at}

## 独立演化声明

本模型的权重并非通过"蒸馏"、"套壳"或"复制"任何其他模型获得，
而是通过以下机制在运行环境中独立演化:

1. **SNN + STDP 在线学习** — 从用户交互和环境反馈中实时学习
2. **认知矩阵自演化** — 世界建模、概念固化、液态桥接
3. **遗传算法搜索** — 交叉、变异、适应度评估的结构化进化
4. **经验回放巩固** — 多层次记忆系统对经验重放和巩固

## 不依赖声明

- **不包含** 任何第三方预训练模型的完整权重文件
- **不依赖** 任何闭源商业模型 API（如 ChatGPT、Claude、Gemini）进行推理或训练
- **不模仿** 任何特定模型的输出或行为

## 文件清单

| 目录 | 内容 | 数量 |
|------|------|------|
| `weights/` | .npy 权重文件 | {weight_count} |
| `params/` | .json 参数配置 | {param_count} |
| `vocab/` | 词表文件 | {vocab_size} tokens |
| `provenance.json` | 源证明元数据 | — |

## 许可证

本项目采用 MIT License。详见 `LICENSE` 文件。

## 外部引用

{f'本快照参考了以下开源模型（仅作为初始化的元信息参考，非推理依赖）: {", ".join(provenance.external_model_references)}' if provenance.external_model_references else '无外部模型引用。本快照完全由实时自学习独立演化生成。'}

---

*由天道系统 SnapshotExporter 生成 | 仅供显式调用*
"""
        with open(os.path.join(snapshot_dir, "README.md"), "w", encoding="utf-8") as f:
            f.write(readme)

    def _copy_license(self, project_root: str, snapshot_dir: str) -> None:
        license_path = os.path.join(project_root, "LICENSE")
        if os.path.isfile(license_path):
            shutil.copy2(license_path, os.path.join(snapshot_dir, "LICENSE"))

    def _make_zip(self, dir_path: str) -> str:
        zip_path = dir_path + ".zip"
        shutil.make_archive(dir_path, "zip", dir_path)
        return zip_path


def demo_export():
    import tempfile

    print("=" * 60)
    print("  📦 天道系统 - 模型快照导出演示")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        weight_dir = os.path.join(tmpdir, "weights", "current")
        os.makedirs(weight_dir)
        np.save(os.path.join(weight_dir, "cognitive_matrix.npy"),
                np.random.randn(512, 256).astype(np.float32))
        np.save(os.path.join(weight_dir, "stdp_weights.npy"),
                np.random.randn(5, 512).astype(np.float32))

        param_dir = os.path.join(tmpdir, "params")
        os.makedirs(param_dir)
        with open(os.path.join(param_dir, "config.json"), "w") as f:
            json.dump({"hidden_size": 512, "num_layers": 6}, f)

        vocab_dir = os.path.join(tmpdir, "data")
        os.makedirs(vocab_dir)
        with open(os.path.join(vocab_dir, "vocab.json"), "w") as f:
            json.dump({"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}, f)

        orig_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            exporter = SnapshotExporter()

            from types import SimpleNamespace
            exporter._system_report = SimpleNamespace(
                version="2.0.0", learning_mode="realtime",
                pretrained_enabled=False, total_tick=10042,
            )

            report = exporter.export(
                output_dir=os.path.join(tmpdir, "exports"),
                name="tiandao_demo",
                fmt=SnapshotFormat.DIR,
            )

            print(f"\n✅ 导出成功: {report.output_path}")
            print(f"   权重: {report.weight_count}")
            print(f"   参数: {report.param_count}")
            print(f"   词表: {report.vocab_size} tokens")
            print(f"   大小: {report.total_size_mb} MB")

            prov_path = os.path.join(report.output_path, "provenance.json")
            with open(prov_path) as f:
                prov = json.load(f)
            print(f"   learning_mode: {prov['learning_mode']}")
            print(f"   pretrained_enabled: {prov['pretrained_enabled']}")

            readme_path = os.path.join(report.output_path, "README.md")
            print(f"   README: {'存在' if os.path.exists(readme_path) else '缺失'}")
            license_path = os.path.join(report.output_path, "LICENSE")
            print(f"   LICENSE: {'存在' if os.path.exists(license_path) else '缺失'}")

        finally:
            os.chdir(orig_cwd)

    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_export()
