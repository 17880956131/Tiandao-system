# -*- coding: utf-8 -*-
"""
天道自演化架构 — 统一自演化入口
SelfEvolvingOrchestrator: 三层全部串起来

此文件为 re-export 壳，真实实现拆分到以下子模块：
- self_evolving_orchestrator_types.py: 类型定义、常量
- self_evolving_orchestrator_bootstrap.py: bootstrap() 及初始化逻辑
- self_evolving_orchestrator_trainer.py: train_step() 及训练逻辑
- self_evolving_orchestrator_response.py: respond() 及响应逻辑
"""
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[7]


def _load_training_corpus() -> List[str]:
    """从 data/datasets/synthetic/ 加载真实训练语料"""
    corpus = []
    project_root = PROJECT_ROOT
    txt_path = project_root / "data" / "datasets" / "synthetic" / "corpus.txt"
    jsonl_path = project_root / "data" / "datasets" / "synthetic" / "corpus.jsonl"
    if txt_path.exists():
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped and len(stripped) >= 2:
                        corpus.append(stripped)
        except Exception as e:
            print(f"  ⚠ corpus.txt 读取失败: {e}")
    if not corpus and jsonl_path.exists():
        try:
            import json
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        try:
                            obj = json.loads(stripped)
                            text = obj.get("text", "").strip()
                            if text and len(text) >= 2:
                                corpus.append(text)
                        except json.JSONDecodeError:
                            if len(stripped) >= 2:
                                corpus.append(stripped)
        except Exception as e:
            print(f"  ⚠ corpus.jsonl 读取失败: {e}")
    if not corpus:
        corpus = ["人工智能", "神经网络", "深度学习", "认知科学", "天道系统"]
    return corpus


# 导入所有子模块的 Mixin 类
from common.L5_2_services.orchestrators.self.evolving.orchestrator.bootstrap import (
    SelfEvolvingOrchestratorBootstrapMixin,
)
from common.L5_2_services.orchestrators.self.evolving.orchestrator.trainer import (
    SelfEvolvingOrchestratorTrainerMixin,
)
from common.L5_2_services.orchestrators.self.evolving.orchestrator.response import (
    SelfEvolvingOrchestratorResponseMixin,
)

# 导入必需的依赖（保持向后兼容）
import torch
import logging

from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
from common.L4_0_engines.modeling import SelfAssemblingModel
from common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline import (
    TrainingLogReplay, WeightStackPipeline, SelfOrganizingSystem,
)

_logger = logging.getLogger("SelfEvolving")

from common.L1_0_definitions.constants import SEP


class SelfEvolvingOrchestrator(
    SelfEvolvingOrchestratorBootstrapMixin,
    SelfEvolvingOrchestratorTrainerMixin,
    SelfEvolvingOrchestratorResponseMixin,
):
    """
    (P37 审计：项目共61个Orchestrator类。SelfEvolvingOrchestrator是自进化编排器统一入口(L5)，Mixins组合：Bootstrap+Trainer+Response，负责硬件探测→自组装模型→重放→权重叠加管道。)

    统一入口: 每次启动时:
      1. 硬件探测 → HardwareProfile
      2. 自组装模型 → SelfAssemblingModel
      3. 读取训练日志 → 重放→重建权重 (或用种子冷启动)
      4. 自组织系统 → SelfOrganizingSystem
      5. 权重叠加管道 → WeightStackPipeline (每次训练后)
      6. 进入循环
    """

    def __init__(self, load_existing: bool = True, mode: str = "language_understanding"):
        # 调用所有 Mixin 的 __init__
        SelfEvolvingOrchestratorBootstrapMixin.__init__(self, load_existing, mode=mode)


__all__ = [
    "SelfEvolvingOrchestrator",
    "SelfEvolvingOrchestratorBootstrapMixin",
    "SelfEvolvingOrchestratorTrainerMixin",
    "SelfEvolvingOrchestratorResponseMixin",
]


# ═══════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser(description="天道自演化架构")
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--train", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"\n{SEP}")
    print(f"  天道自演化架构 v16.0 — 模型自组装+系统自组织+权重自演化")
    print(f"{SEP}\n")

    orch = SelfEvolvingOrchestrator()

    # 硬件探测
    print("  ── 硬件探测 ──")
    hw = orch.hardware
    gpu_info = f"{hw.gpu_type}({hw.gpu_mem_mb}MB)" if hw.gpu_type != "none" else "无"
    print(f"  CPU: {hw.cpu_cores}核  RAM: {hw.ram_mb//1024}GB")
    print(f"  GPU: {gpu_info}  NPU: {'✅' if hw.npu_available else '❌'}")
    print(f"  摄像头: {'✅' if hw.camera_available else '❌'}  麦克风: {'✅' if hw.mic_available else '❌'}")
    print()

    if args.bootstrap or args.train > 0:
        seed = args.seed or None
        report = orch.bootstrap(from_seed=seed)

    if args.train > 0:
        print(f"\n  ═══ 训练 {args.train} 步 ═══\n")
        corpus = _load_training_corpus()
        print(f"  📚 加载训练语料: {len(corpus)} 条 (来源: data/datasets/synthetic/)")
        print(f"  {'步':>4} | {'Loss':>8} | {'bootstrap':>6} | {'ent':>6} | {'n_conc':>6} | checksum")
        print(f"  {'─'*4}─┼─{'─'*8}─┼─{'─'*6} ┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*16}")

        optimizer = torch.optim.AdamW(orch.model.parameters(), lr=0.0005)
        for i in range(args.train):
            text = corpus[i % len(corpus)]
            r = orch.train_step(text, optimizer)
            if i % 5 == 0 or i < 2 or i >= args.train - 2:
                cs = orch.replay.log[-1].weight_checksum if orch.replay.log else "---"
                nc = r.get('n_concepts', orch.n_concepts)
                print(f"  {r['step']:4d} | {r['loss']:8.4f} | {r['self_p']:6.3f} | "
                      f"{r['entropy']:6.3f} | {nc:6d} | {cs}")

    if args.verify:
        print(f"\n  ── 自检 ──")
        checks = orch.verify_all()
        print(f"  日志完整性: {'✅' if checks['log_integrity']['ok'] else '❌'} "
              f"{checks['log_integrity']['msg']}")
        stack = checks.get("stack", {})
        print(f"  权重Stack: {stack.get('stacks',0)}次叠加, {stack.get('cleaned',0)}次清洗, "
              f"{stack.get('verify_errors',0)}错误")
        if stack.get('last_merged'):
            print(f"  最近叠加: 剪枝{stack.get('last_pruned_pct',0)}%, "
                  f"历史{stack.get('last_history_count',0)}份, "
                  f"积累{stack.get('history_size',0)}快照")

    print(f"\n{SEP}")
    print(f"  自演化架构完成")
    print(f"  模型: {'自组装' if orch._initialized else '未初始化'}")
    print(f"  系统: {'自组织' if orch._initialized else '未初始化'}")
    ws = report.get("weights", {}).get("source", "unknown")
    weight_label = {
        "storage_layer": "StorageLayer(safetensors)",
        "checkpoint": "Checkpoint(.pt)",
        "log_replay": "日志回放",
        "seed_cold": "种子冷启动",
    }.get(ws, ws)
    print(f"  权重: {weight_label}")
    print(f"{SEP}")
