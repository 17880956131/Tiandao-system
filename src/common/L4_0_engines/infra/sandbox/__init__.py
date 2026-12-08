# -*- coding: utf-8 -*-
"""自主自由化算法推演沙盒 — 自举生成 + 沙箱执行 + 100次验证 + 动态注册

四阶段流水线:
  Generator   → 从现有算法变异/交叉生成新算法 (AlgoGene)
  Sandbox     → AST审核 + 资源限制 + 隔离执行 (SandboxExecutor)
  Verifier    → 100次沙箱执行 + 全部通过判定 (VerificationEngine)
  Registry    → 100/100后自动写入插件系统 (DynamicAlgorithmRegistry)

规则:
  - 所有新算法必须通过 100 次沙箱验证 (0 容错)
  - 验证通过后自动生成 plugin_auto_*.py 文件
  - 更新 plugins.yaml 配置, 注册到 PluginManager
  - 历史记录写入 configs/registry.json

用法:
  from common.L4_0_engines.infra.sandbox import (
      AlgorithmGenerator, SandboxExecutor,
      VerificationEngine, DynamicAlgorithmRegistry,
      run_evolution_cycle,
  )

  generator = AlgorithmGenerator()
  sandbox = SandboxExecutor()
  verifier = VerificationEngine(sandbox)
  registry = DynamicAlgorithmRegistry(".")

  gene = generator.generate()
  report = verifier.verify(gene.code, gene.signature)
  if report.eligible_for_registration():
      registry.register(report, gene.code, gene.signature)
"""

from .generator import AlgorithmGenerator, AlgoGene, AlgoMutator
from .sandbox import SandboxExecutor, SandboxQuota, SandboxResult, ASTAuditor
from .verifier import VerificationEngine, VerificationReport, SingleRunResult
from .registry import DynamicAlgorithmRegistry, RegistrationRecord

import logging
import time

logger = logging.getLogger("SandboxEvolve")


def run_evolution_cycle(project_root: str = ".",
                         generations: int = 5,
                         templates: dict = None,
                         verbose: bool = True) -> dict:
    """一次完整的进化周期: 生成→验证→注册

    Args:
        project_root: 项目根目录
        generations: 进化代数
        templates: 初始算法模板 {name: code}
        verbose: 是否打印进度

    Returns:
        统计: {registered, rejected, total_generated, elapsed_s}
    """
    generator = AlgorithmGenerator()
    if templates:
        for name, code in templates.items():
            generator.register_template(name, code)

    sandbox = SandboxExecutor()
    verifier = VerificationEngine(sandbox)
    registry = DynamicAlgorithmRegistry(project_root)

    stats = {"registered": 0, "rejected": 0, "total_generated": 0,
              "elapsed_s": 0.0}
    t0 = time.perf_counter()

    for gen in range(generations):
        if verbose:
            logger.info("进化第 %d/%d 代", gen + 1, generations)

        gene = generator.generate(mutation_rate=0.5 + gen * 0.1)
        stats["total_generated"] += 1

        report = verifier.verify(gene.code, gene.signature)

        if verbose:
            logger.info(VerificationEngine.quick_report_summary(report))

        if report.eligible_for_registration():
            rec = registry.register(
                report, gene.code, gene.signature,
                source_generation=gene.generation)
            if rec:
                stats["registered"] += 1
        else:
            stats["rejected"] += 1

    stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return stats


__all__ = [
    "AlgorithmGenerator", "AlgoGene", "AlgoMutator",
    "SandboxExecutor", "SandboxQuota", "SandboxResult", "ASTAuditor",
    "VerificationEngine", "VerificationReport", "SingleRunResult",
    "DynamicAlgorithmRegistry", "RegistrationRecord",
    "run_evolution_cycle",
]
