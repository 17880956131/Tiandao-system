# -*- coding: utf-8 -*-
"""
想象力网关（Phase 10-补丁9 P0-2）

统一想象力可调用入口：心理模拟（生成→模拟→反思→评分/排序）。
- imagine(prompt, mode="system")：ImaginationSystem 迭代闭环
  （CreativeGenerator 生成 → RealitySimulator 验证 → CreativeReflector 反思修正 → 评分）
- imagine(prompt, mode="pipeline")：BrainstormPipeline 批量管道
  （候选生成 → BrainstormFilter 安全/逻辑/物理/语义红线过滤 → 模拟 → 新颖性评分排序）

审计背景：想象力机制完整但未接入系统运行时（无激活记录）——本网关提供动态激活入口。
world_model 衔接 P0-1 WorldModelGateway（预测基座，L8 不可用不影响想象力运行）。
L8：任一环节不可用 → 结构化空结果，不 crash；L13：激活报告。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.imagination_gateway")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("imagination_gateway")
        if isinstance(cfg, dict):
            return cfg.get("imagination_gateway", {}) or cfg
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class ImaginationGateway(BaseSingleton):
    """想象力统一入口（单例）：system 迭代闭环 / pipeline 批量管道"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.seed = int(cfg.get("seed", 42))
        self.default_mode = str(cfg.get("default_mode", "system"))
        self.max_iter = int(cfg.get("max_iter", 3))
        self.num_candidates = int(cfg.get("num_candidates", 10))
        self.top_k = int(cfg.get("top_k", 3))
        self._system = None
        self._pipeline = None
        self._stats: Dict[str, int] = {"system": 0, "pipeline": 0,
                                       "degraded": 0}
        # 衔接 P0-1 世界模型（L8：不可用不影响想象力，仅日志）
        wm = None
        try:
            from common.L4_0_engines.cognitive.world_model_gateway import (
                WorldModelGateway,
            )
            wm = WorldModelGateway.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("想象力网关: 世界模型不可用(跳过): %s", e)
        # 衔接知识图谱（L8：不可用则想象力仅用内置 KG 规则表）
        kg = None
        try:
            from common.L4_0_engines.vision.pipeline.cognitive import KnowledgeGraph
            kg = KnowledgeGraph()
            kg.initialize()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("想象力网关: 知识图谱不可用(用内置规则表): %s", e)
        try:
            from common.L4_0_engines.cognitive.imagination.pipeline import (
                BrainstormPipeline,
                ImaginationSystem,
            )
            self._system = ImaginationSystem(world_model=wm, kg_query=kg, seed=self.seed)
            self._pipeline = BrainstormPipeline(
                world_model=wm, kg_query=kg, seed=self.seed)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("想象力网关: 想象力组件不可用(降级): %s", e)
            self._system = None
            self._pipeline = None
        logger.info("想象力网关激活: mode=%s system=%s pipeline=%s",
                    self.default_mode,
                    "可用" if self._system else "不可用",
                    "可用" if self._pipeline else "不可用")

    # ── 主接口 ──

    def _maybe_audit(self, result: Any) -> Any:
        """[P0-B6 联动断点修复] 想象产出 KAN 可审计（L8 降级不阻塞，无递归——
        复用 ImaginationKanAudit 的状态提取+审计，不在网关内重造）"""
        try:
            from common.L4_0_engines.cognitive.imagination_kan_audit import (
                ImaginationKanAudit,
            )
            _aud = ImaginationKanAudit.get_instance()
            if _aud is not None and _aud.ok:
                s, a, n = _aud._find_state(result)
                if s is not None and n is not None:
                    return _aud.audit_transition(s, a, n)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_maybe_audit 执行失败: %s", e)
        return None

    def imagine(self, prompt: str, mode: Optional[str] = None,
                **kwargs) -> Dict[str, Any]:
        """想象力调用：system（迭代闭环）/ pipeline（批量管道）。

        L8：组件不可用 → 结构化空结果（ok=False，不 crash）。
        """
        mode = mode or self.default_mode
        try:
            if mode == "pipeline" and self._pipeline is not None:
                self._stats["pipeline"] += 1
                result = self._pipeline.run(
                    prompt, num_candidates=kwargs.get("num_candidates",
                                                      self.num_candidates),
                    top_k=kwargs.get("top_k", self.top_k),
                    temperature=kwargs.get("temperature", 1.2))
                return {"ok": True, "mode": "pipeline", "result": result,
                        "audit": self._maybe_audit(result)}
            if self._system is not None:
                self._stats["system"] += 1
                result = self._system.imagine(
                    prompt, max_iter=kwargs.get("max_iter", self.max_iter),
                    temperature=kwargs.get("temperature", 1.2))
                return {"ok": True, "mode": "system", "result": result,
                        "audit": self._maybe_audit(result)}
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("想象力网关: 调用降级(空结果): %s", e)
        self._stats["degraded"] += 1
        return {"ok": False, "mode": mode, "error": "imagination_unavailable",
                "result": None}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ImaginationGateway (Phase 10-补丁9 P0-2)",
            "ok": self.ok,
            "active": self.ok and (self._system is not None
                                   or self._pipeline is not None),
            "system_ok": self._system is not None,
            "pipeline_ok": self._pipeline is not None,
            "stats": dict(self._stats),
            "detail": ("system 迭代闭环 + pipeline 批量管道"
                       if self._system and self._pipeline
                       else "组件部分不可用(降级)"),
        }
