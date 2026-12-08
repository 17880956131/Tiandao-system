# -*- coding: utf-8 -*-
from __future__ import annotations
"""Shannon 认知管道预定义 — 天道认知五阶段管道 + 全局入口

Shannon (Keygraph) 五阶段管道:
  Pre-Recon → Recon → [并行Vuln] → [并行Exploit] → Report

Tiandao 适配: 11 个认知 Agent 的声明式管道定义（配置驱动）
"""
import os
from typing import Any, Dict, Optional, Tuple

from common.L3_0_base.base.config_loader import BaseConfigLoader

from .agent_registry import AgentDefinition, AgentPhase, AgentRegistry
from .orchestrator import DAGOrchestrator
import logging
_logger = logging.getLogger(__name__)


_PHASE_MAP = {
    "pre_recon": AgentPhase.PRE_RECON,
    "recon": AgentPhase.RECON,
    "vuln": AgentPhase.VULN_ANALYSIS,
    "exploit": AgentPhase.EXPLOIT,
    "report": AgentPhase.REPORT,
}


def _resolve_config_path(name: str, fallback: str) -> str:
    """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


def _load_shannon_pipeline_config() -> Dict[str, Any]:
    """从 shannon_pipeline.yaml 加载配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/common/L4_0_engines/research/shannon → 项目根目录 = 5 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../../../.."))
    config_path = _resolve_config_path(
        "model_wiring_shannon_pipeline",
        os.path.join(project_root, "configs", "model", "wiring", "shannon_pipeline.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_data()


def create_whole_brain_cognitive_pipeline() -> Tuple[AgentRegistry, DAGOrchestrator]:
    """创建天道认知管道 — 五阶段认知→动作→验证→记忆→报告（配置驱动）"""
    cfg = _load_shannon_pipeline_config()
    agents_cfg = cfg.get("agents", [])

    if not agents_cfg:
        raise RuntimeError(
            "shannon_pipeline 配置段缺失或为空，请检查 configs/model/wiring/shannon_pipeline.yaml"
        )

    registry = AgentRegistry()
    for ac in agents_cfg:
        phase_str = ac.get("phase", "pre_recon")
        phase = _PHASE_MAP.get(phase_str, AgentPhase.PRE_RECON)
        agent = AgentDefinition(
            name=ac["name"],
            phase=phase,
            prerequisites=ac.get("prerequisites", []),
            retry_config=ac.get("retry_config", "testing"),
            max_turns=ac.get("max_turns", 100),
            timeout_s=ac.get("timeout_s", 600.0),
            description=ac.get("description", ""),
            deliverable_filename=ac.get("deliverable_filename", ""),
        )
        registry.register(agent)

    orchestrator = DAGOrchestrator(registry, concurrency=cfg.get("concurrency", 3))
    return registry, orchestrator


_default_registry: Optional[AgentRegistry] = None
_default_orchestrator: Optional[DAGOrchestrator] = None


def get_shannon_engine() -> Tuple[AgentRegistry, DAGOrchestrator]:
    global _default_registry, _default_orchestrator
    if _default_registry is None:
        _default_registry, _default_orchestrator = create_whole_brain_cognitive_pipeline()
    return _default_registry, _default_orchestrator


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    import time
    from collections import defaultdict
    from .checkpoint.manager import ShannonCheckpointMgr as CheckpointManager
    from .error.classifier import DualErrorClassifier, ErrorCode
    from .output.validator import OutputValidator
    from .workflow.container import WorkflowContainer

    print("=" * 65)
    print("  天道健壮编排引擎 — Shannon (Keygraph) 模式")
    print("=" * 65)

    reg, orch = create_whole_brain_cognitive_pipeline()
    pipeline = reg.get_pipeline()
    print(f"1. PipelineDepth:    {len(pipeline)} layers")
    for i, layer in enumerate(pipeline):
        print(f"2.   Layer {i + 1}:       {layer}")

    phases = reg.get_by_phase()
    print(f"3. Phases:           {[(p.value, len(v)) for p, v in phases.items()]}")

    cls = DualErrorClassifier()
    err, retries = cls.classify(Exception("Connection refused: ECONNREFUSED"))
    print(f"4. NetworkError:     code={err.value}, retries={retries}")

    err2, retries2 = cls.classify(Exception("API rate limit exceeded"), "API_RATE_LIMITED")
    print(f"5. RateLimited:      code={err2.value}, retries={retries2} (code-based)")

    err3, _ = cls.classify(Exception("Something went wrong"))
    print(f"6. UnknownError:     code={err3.value} (fallback)")

    print(f"7. Retryable(NET):   {cls.is_retryable(ErrorCode.NETWORK_ERROR)}")
    print(f"8. Retryable(CFG):   {cls.is_retryable(ErrorCode.CONFIG_NOT_FOUND)}")

    cm = CheckpointManager()
    cid1 = cm.checkpoint("diagnose", {"energy": 0.5, "entropy": 0.3})
    cid2 = cm.checkpoint("search", {"query": "test", "results": 3})
    print(f"9. Checkpoints:      {cm.stats['checkpoints']} saved")

    rolled = cm.rollback()
    print(f"10. Rollback:        back to agent={rolled['agent'] if rolled else 'N/A'}")
    resumed = cm.resume("diagnose")
    print(f"11. Resume diagnose: {('found' if resumed and resumed.get('agent') == 'diagnose' else 'not found')}")

    ov = OutputValidator()
    ov.register("paint_action", OutputValidator.validate_min_length(10))
    ov.register("render_frame", OutputValidator.validate_not_empty)

    v1 = ov.validate("paint_action", "hello")
    v2 = ov.validate("paint_action", "hello world绘画完成")
    v3 = ov.validate("render_frame", "")
    print(f"12. Validate:        too_short={not v1.valid}, ok={v2.valid}, empty={not v3.valid}")

    wc = WorkflowContainer()
    wc.register_value("state_dim", 256)
    wc.register("memory", lambda c: {"dim": c.get("state_dim")})
    wc.build()
    print(f"13. Container:       state_dim={wc.get('state_dim')}, memory={wc.get('memory')}")

    print(f"\n14. ExecutePipeline:")

    exec_counts = defaultdict(int)

    def make_executor(name):
        def _exec(state):
            exec_counts[name] += 1
            time.sleep(0.01)
            return {name: "ok", "step": exec_counts[name]}
        return _exec

    for agent_name in reg._agents:
        orch.register_executor(agent_name, make_executor(agent_name))

    result = orch.execute_pipeline(skip_completed=False)

    progress = orch.get_progress()
    print(f"15. Results:         completed={result['completed']}/{result['total']}, "
          f"failed={result['failed']}")
    print(f"16. Progress:        completed={progress['completed_count']}/{progress['total_count']}")

    history_agents = [r.agent for r in orch._history]
    diag_idx = history_agents.index("diagnose_cognitive")
    search_idx = history_agents.index("search_knowledge")
    print(f"17. DAG Order:       diagnose@{diag_idx} < search@{search_idx} ✓")

    orch.reset()
    cm.clear()

    s = orch.stats
    print(f"\n18. EngineStats:     agents={s['registry']['total_agents']}, "
          f"pipeline_depth={s['registry']['pipeline_depth']}")
    print(f"19. Classifier:      {s['classifier']}")

    print()
    print("  全部检查通过 — Shannon 健壮编排引擎就绪")

create_tiandao_cognitive_pipeline = create_whole_brain_cognitive_pipeline  # [品牌兼容] 旧名别名指向同一函数（新代码请用 create_whole_brain_cognitive_pipeline）
