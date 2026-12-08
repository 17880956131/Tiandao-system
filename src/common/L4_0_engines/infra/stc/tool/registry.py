from __future__ import annotations
from common.L3_0_base import BaseModule
import hashlib
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._types import ToolDomain, ToolCapability
from common.L3_0_base.base.tool.tool_registry import BaseToolRegistry

import numpy as np

logger = logging.getLogger(__name__)


class StcToolRegistry(BaseToolRegistry):
    """按领域索引的工具注册中心 - 继承 BaseToolRegistry 以统一类型层级（规则 C）。

    本类用 ToolCapability + 领域索引 + 关键词索引设计，与基类 BaseTool 子类化哲学不同。
    基类通用方法在本类中被重写以兼容 ToolCapability 存储。
    """
    def __init__(self, name: str = "StcToolRegistry", config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        # 重置为 stc 的 ToolCapability 存储（覆盖基类的 BaseTool 字典）
        self._tools: Dict[str, ToolCapability] = {}
        self._domain_index: Dict[ToolDomain, List[str]] = {
            d: [] for d in ToolDomain}
        self._keyword_index: Dict[str, List[str]] = {}
        self._register_builtin_tools()

    def _register_builtin_tools(self) -> None:
        self.register(ToolCapability(
            tool_id="wownnow_3d", name="WowNow 智能制造",
            domain=ToolDomain.INDUSTRIAL_DESIGN,
            description="文字/语音→3D可制造设计方案→实体生产交付。支持外观、结构、材质生成。",
            keywords=["3d", "外观", "制造", "生产", "外壳", "结构", "打印", "雕刻",
                       "实物", "模型", "产品", "模具", "铸造", "徽章", "玩具"],
            input_schema={"type": "text", "max_length": 500},
            output_schema={"type": "3d_model", "format": "stl/step"}))

        self.register(ToolCapability(
            tool_id="makegpt_iot", name="MakeGPT IoT方案",
            domain=ToolDomain.IOT_EMBEDDED,
            description="自然语言→IoT组件清单+固件代码+组装说明。专攻嵌入式与物联网。",
            keywords=["iot", "物联网", "固件", "嵌入式", "传感器", "电路", "arduino",
                       "esp32", "蓝牙", "wifi", "组件", "连接", "故事机"],
            input_schema={"type": "text", "max_length": 300},
            output_schema={"type": "iot_bundle", "format": "code+bom+instructions"}))

        self.register(ToolCapability(
            tool_id="celus_eda", name="CELUS 电子设计",
            domain=ToolDomain.ELECTRONICS_EDA,
            description="文本指令→完整系统架构+原理图+元器件兼容性验证。电子工程自动化。",
            keywords=["原理图", "pcb", "电路设计", "元器件", "电子", "硬件设计",
                       "机械臂", "传感器接口", "芯片选型", "电路板"],
            input_schema={"type": "text", "max_length": 400},
            output_schema={"type": "eda_design", "format": "schematic+bom"}))

        self.register(ToolCapability(
            tool_id="gensoc_xmos", name="GenSoC XMOS 芯片生成",
            domain=ToolDomain.SEMICONDUCTOR_SOC,
            description="自然语言→系统级芯片SoC。实时、可重构、确定性行为。硬件级AI生成。",
            keywords=["soc", "芯片", "fpga", "asic", "硬件加速", "语音处理",
                       "实时处理", "可重构", "信号处理", "定制芯片"],
            input_schema={"type": "text", "max_length": 300},
            output_schema={"type": "soc_bitstream", "format": "vhdl/verilog+bitstream"}))

        self.register(ToolCapability(
            tool_id="marble_world", name="Marble 3D世界构建",
            domain=ToolDomain.VIRTUAL_WORLD,
            description="一句话/一张图→完整可交互3D世界→导出专业引擎。虚拟测试与数字孪生。",
            keywords=["3d", "世界", "虚拟", "交互", "模拟", "测试", "场景",
                       "数字孪生", "渲染", "沉浸", "预览"],
            input_schema={"type": "text_or_image", "max_length": 300},
            output_schema={"type": "3d_world", "format": "usd/gltf"}))

        self.register(ToolCapability(
            tool_id="tiandao_internal", name="天道内部生成",
            domain=ToolDomain.INTERNAL,
            description="天道自身：软件架构生成、模型进化、DNA孵化、权重蒸馏。内部万能建造器。",
            keywords=["模型", "架构", "训练", "进化", "蒸馏", "权重", "基因",
                       "软件", "代码", "优化", "推理", "管道"],
            input_schema={"type": "text", "max_length": 500},
            output_schema={"type": "model_or_code", "format": "gene_sequence+weights"}))

    def register(self, tool: ToolCapability) -> None:
        self._tools[tool.tool_id] = tool
        self._domain_index[tool.domain].append(tool.tool_id)
        for kw in tool.keywords:
            self._keyword_index.setdefault(kw.lower(), []).append(tool.tool_id)

    def unregister(self, tool_id: str) -> None:
        tool = self._tools.pop(tool_id, None)
        if tool is None:
            return
        self._domain_index[tool.domain].remove(tool_id)
        for kw in tool.keywords:
            idx = self._keyword_index.get(kw.lower(), [])
            if tool_id in idx:
                idx.remove(tool_id)

    def search(self, query: str, limit: int = 3) -> List[ToolCapability]:
        query_lower = query.lower()
        scored: List[Tuple[float, ToolCapability]] = []

        for tid, tool in self._tools.items():
            keyword_hits = sum(1 for kw in tool.keywords
                                if kw.lower() in query_lower)
            keyword_score = keyword_hits / max(len(tool.keywords), 1) * 0.6

            desc_hit = 0.1 if any(w in query_lower for w in tool.description.split()) else 0

            score = keyword_score + desc_hit + tool.reliability_score * 0.3
            if keyword_hits > 0 or desc_hit > 0:
                scored.append((score, tool))

        scored.sort(key=lambda x: -x[0])
        return [t for _, t in scored[:limit]]

    def get_by_domain(self, domain: ToolDomain) -> List[ToolCapability]:
        return [self._tools[tid] for tid in self._domain_index.get(domain, [])]

    def get(self, tool_id: str) -> Optional[ToolCapability]:
        return self._tools.get(tool_id)

    def list_all(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self._tools.values()]

    def get_registry_stats(self) -> Dict[str, Any]:
        return {
            "total_tools": len(self._tools),
            "domains": {d.value: len(self._domain_index[d])
                         for d in ToolDomain},
            "keyword_index_size": len(self._keyword_index),
            "tool_reliabilities": {
                tid: round(t.reliability_score, 3)
                for tid, t in self._tools.items()},
        }


# 兼容别名：保持向后兼容，旧代码 ToolRegistry 即 StcToolRegistry
ToolRegistry = StcToolRegistry


class IntentRouterTool(BaseModule):
    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.registry = registry or ToolRegistry()
        self._dispatch_history: List[IntentFragment] = []
        self._dispatch_count = 0

        self.domain_keywords: Dict[ToolDomain, List[str]] = {
            ToolDomain.INDUSTRIAL_DESIGN: [
                "外观", "外壳", "3d", "实物", "生产", "制造", "打印", "雕刻",
                "模型", "结构", "模具", "铸造", "产品", "徽章", "玩具",
                "形状", "设计外观", "造型", "打印出来"],
            ToolDomain.IOT_EMBEDDED: [
                "物联网", "传感器", "固件", "嵌入式", "arduino", "esp32",
                "蓝牙", "wifi", "连接", "控制", "电路", "组件",
                "故事", "播放", "录音", "语音", "互动", "触碰"],
            ToolDomain.ELECTRONICS_EDA: [
                "原理图", "pcb", "电路板", "元器件", "电子", "硬件",
                "布线", "机械臂", "电机", "驱动", "接口"],
            ToolDomain.SEMICONDUCTOR_SOC: [
                "芯片", "soc", "fpga", "加速", "硬件加速", "实时处理",
                "定制芯片", "语音处理", "信号处理"],
            ToolDomain.VIRTUAL_WORLD: [
                "虚拟", "3d世界", "预览", "模拟", "测试环境", "数字孪生",
                "沉浸", "交互场景", "渲染"],
            ToolDomain.INTERNAL: [
                "模型", "训练", "架构", "进化", "蒸馏", "权重",
                "推理", "优化", "软件", "代码生成"],
        }

    def decompose_and_route(self, utterance: str,
                             cognitive_signal: Optional[Dict] = None
                             ) -> Dict[str, Any]:
        signal = cognitive_signal or {"energy": 0.7, "entropy": 0.3, "attention": 0.5}
        utterance_lower = utterance.lower()

        fragments: List[IntentFragment] = []
        domain_scores: Dict[ToolDomain, float] = {}

        for domain, kws in self.domain_keywords.items():
            hits = sum(1 for kw in kws if kw in utterance_lower)
            if hits > 0:
                domain_scores[domain] = hits / max(len(kws), 1)

        if not domain_scores:
            domain_scores[ToolDomain.INTERNAL] = 0.3

        sorted_domains = sorted(domain_scores.items(), key=lambda x: -x[1])

        for domain, score in sorted_domains:
            if score >= 0.01:
                tools = self.registry.search(utterance, limit=3)

                matched_keywords = [
                    kw for kw in self.domain_keywords.get(domain, [])
                    if kw in utterance_lower]
                fragment_text = (
                    f"{utterance[:60]}[{domain.value}]" if not matched_keywords
                    else f"{'+'.join(matched_keywords[:3])}_task")

                frag = IntentFragment(
                    intent_id=f"int_{self._dispatch_count}_{domain.value[:4]}",
                    parent_utterance=utterance,
                    fragment=fragment_text,
                    domain=domain,
                    confidence=min(0.95, score * 2.0),
                    tool_candidates=[t.tool_id for t in tools],
                )

                if tools:
                    selected = self._select_best_tool(tools, signal, utterance)
                    frag.dispatched_to = selected.tool_id

                fragments.append(frag)
                self._dispatch_count += 1

        if not fragments:
            internal = self.registry.get("tiandao_internal")
            if internal:
                frag = IntentFragment(
                    intent_id=f"int_{self._dispatch_count}_internal",
                    parent_utterance=utterance,
                    fragment=utterance[:60],
                    domain=ToolDomain.INTERNAL,
                    confidence=0.5,
                    tool_candidates=["tiandao_internal"],
                    dispatched_to="tiandao_internal")
                fragments.append(frag)
                self._dispatch_count += 1

        self._dispatch_history.append(fragments[0] if fragments else None)
        if len(self._dispatch_history) > 200:
            self._dispatch_history = self._dispatch_history[-100:]

        return {
            "utterance": utterance[:100],
            "fragments": [f.to_dict() for f in fragments],
            "fragment_count": len(fragments),
            "primary_tool": fragments[0].dispatched_to if fragments else None,
            "domains_detected": [f.domain.value for f in fragments],
            "cognitive_signal": signal,
        }

    def _select_best_tool(self, candidates: List[ToolCapability],
                            signal: Dict[str, float],
                            utterance: str) -> ToolCapability:
        entropy = signal.get("entropy", 0.3)
        if entropy > 0.7 and len(candidates) > 1:
            return candidates[1]

        return candidates[0]

    def simulate_execution(self, fragment: IntentFragment) -> Dict[str, Any]:
        tool = self.registry.get(fragment.dispatched_to) if fragment.dispatched_to else None

        if tool is None:
            fragment.executed = True
            fragment.success = False
            fragment.result_summary = "no tool available"
            return {"success": False, "reason": "no_tool", "fragment": fragment.to_dict()}

        t0 = time.time()

        base_success_prob = tool.reliability_score

        completion_keywords = {
            ToolDomain.INDUSTRIAL_DESIGN: ["生成3D模型", "输出STL文件", "制造方案已就绪"],
            ToolDomain.IOT_EMBEDDED: ["生成固件代码", "输出BOM清单", "组装说明已生成"],
            ToolDomain.ELECTRONICS_EDA: ["原理图已生成", "元器件兼容性验证通过"],
            ToolDomain.SEMICONDUCTOR_SOC: ["SoC位流已生成", "VHDL输出完成"],
            ToolDomain.VIRTUAL_WORLD: ["3D世界已构建", "交互场景已就绪"],
            ToolDomain.INTERNAL: ["DNA孵化完成", "模型权重已生成", "架构方案已设计"],
        }

        result_texts = completion_keywords.get(tool.domain, ["任务已完成"])
        result_text = result_texts[hash(fragment.fragment) % len(result_texts)]

        np.random.seed(int(time.time_ns() % (2**31 - 1)))
        success = np.random.random() < base_success_prob
        latency_ms = np.random.uniform(50, 300) * (1.5 - tool.reliability_score)

        fragment.executed = True
        fragment.success = success
        fragment.result_summary = result_text if success else f"failed: {result_text[:40]}"
        fragment.latency_ms = latency_ms

        tool.record_result(success, latency_ms)

        elapsed = (time.time() - t0) * 1000

        logger.info("tool '%s' executed: success=%s latency=%.1fms result='%s'",
                     tool.tool_id, success, elapsed, result_text[:40])

        return {
            "success": success,
            "tool": tool.tool_id,
            "domain": tool.domain.value,
            "latency_ms": round(elapsed, 2),
            "result": result_text,
            "fragment": fragment.to_dict(),
        }

    def get_router_stats(self) -> Dict[str, Any]:
        return {
            "dispatch_count": self._dispatch_count,
            "history_len": len(self._dispatch_history),
            "registry_stats": self.registry.get_registry_stats(),
        }


class FeedbackOptimizer(BaseModule):
    """[P444] 路由权重未消费（待接线）。

    collect_feedback():343 / optimize_routing():357 写入的 _routing_weights /
    _domain_preferences，仅经 optimize_routing() 返回报告、to_genetics():412 导出、
    inherit_strategy():428 导入（进化 DNA 流转）。实际在线路由决策并不读取它们：
    _select_best_tool():247 仅按 entropy 选 candidates[0]/[1]，
    simulate_execution():267 仅用 tool.reliability_score。
    即反馈优化尚未反哺在线工具选择。
    """
    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.registry = registry or ToolRegistry()
        self._feedback_records: List[Dict[str, Any]] = []
        self._domain_preferences: Dict[ToolDomain, float] = {
            d: 1.0 for d in ToolDomain}
        self._routing_weights: Dict[Tuple[str, str], float] = {}
        self._optimization_round = 0

    def collect_feedback(self, fragment: IntentFragment,
                          execution_result: Dict[str, Any]) -> None:
        record = {
            "time": time.time(),
            "utterance": fragment.parent_utterance[:80],
            "domain": fragment.domain.value,
            "tool": fragment.dispatched_to,
            "success": execution_result.get("success", False),
            "latency_ms": execution_result.get("latency_ms", 0),
            "confidence": fragment.confidence,
            "result": execution_result.get("result", "")[:60],
        }
        self._feedback_records.append(record)
        if len(self._feedback_records) > 500:
            self._feedback_records = self._feedback_records[-250:]

        if fragment.dispatched_to:
            key = (fragment.domain.value, fragment.dispatched_to)
            old = self._routing_weights.get(key, 0.5)
            reward = 0.1 if record["success"] else -0.05
            self._routing_weights[key] = max(0.1, min(1.0, old + reward))

    def optimize_routing(self) -> Dict[str, Any]:
        self._optimization_round += 1

        domain_success: Dict[ToolDomain, List[float]] = {d: [] for d in ToolDomain}
        for rec in self._feedback_records[-50:]:
            domain = ToolDomain(rec["domain"])
            domain_success.setdefault(domain, []).append(float(rec["success"]))

        for domain, scores in domain_success.items():
            if scores:
                avg = sum(scores) / len(scores)
                old = self._domain_preferences.get(domain, 1.0)
                self._domain_preferences[domain] = 0.8 * old + 0.2 * avg

        underperformers = []
        for domain, pref in self._domain_preferences.items():
            if pref < 0.3 and domain != ToolDomain.INTERNAL:
                underperformers.append(domain.value)

        return {
            "round": self._optimization_round,
            "domain_preferences": {
                d.value: round(v, 4) for d, v in self._domain_preferences.items()},
            "routing_weights": {
                f"{k[0]}->{k[1]}": round(v, 4)
                for k, v in sorted(self._routing_weights.items(),
                                    key=lambda x: -x[1])[:10]},
            "underperforming_domains": underperformers,
            "feedback_count": len(self._feedback_records),
        }

    def get_feedback_report(self) -> Dict[str, Any]:
        if not self._feedback_records:
            return {"status": "no_feedback_yet"}

        total = len(self._feedback_records)
        successes = sum(1 for r in self._feedback_records if r["success"])
        recent = self._feedback_records[-20:]
        recent_successes = sum(1 for r in recent if r["success"])

        tool_stats: Dict[str, Dict] = {}
        for rec in self._feedback_records:
            tool = rec.get("tool", "unknown")
            if tool not in tool_stats:
                tool_stats[tool] = {"total": 0, "success": 0, "latencies": []}
            tool_stats[tool]["total"] += 1
            if rec["success"]:
                tool_stats[tool]["success"] += 1
            tool_stats[tool]["latencies"].append(rec.get("latency_ms", 0))

        for tid, stats in tool_stats.items():
            stats["success_rate"] = stats["success"] / max(stats["total"], 1)
            stats["avg_latency"] = (sum(stats["latencies"]) /
                                      max(len(stats["latencies"]), 1))

        return {
            "total_feedback": total,
            "overall_success_rate": successes / max(total, 1),
            "recent_success_rate": recent_successes / max(len(recent), 1),
            "tool_stats": {tid: {
                "success_rate": round(s["success_rate"], 4),
                "total": s["total"],
                "avg_latency_ms": round(s["avg_latency"], 2),
            } for tid, s in tool_stats.items()},
            "optimization": self.optimize_routing(),
        }

    def to_genetics(self) -> Dict[str, Any]:
        prefs = {d.value: v for d, v in self._domain_preferences.items()}
        weights = {f"{k[0]}_{k[1]}": v for k, v in self._routing_weights.items()}

        return {
            "type": "dna",
            "architecture_type": "routing_strategy",
            "generation_rules": {
                "domain_preferences": prefs,
                "routing_weights": weights,
                "round": self._optimization_round,
            },
            "id": f"route_{hashlib.md5(str(prefs).encode()).hexdigest()[:8]}",
            "metadata": {"source": "feedback_optimizer"},
        }

    def inherit_strategy(self, parent_dna: Dict[str, Any]) -> None:
        rules = parent_dna.get("generation_rules", {})
        prefs = rules.get("domain_preferences", {})
        weights = rules.get("routing_weights", {})

        for d_str, v in prefs.items():
            try:
                domain = ToolDomain(d_str)
                old = self._domain_preferences.get(domain, 1.0)
                self._domain_preferences[domain] = 0.5 * old + 0.5 * v
            except ValueError as e:
                logger.warning("inherit_strategy 执行失败: %s", e)

        for key_str, v in weights.items():
            parts = key_str.rsplit("_", 1) if "_" in key_str else (key_str, "0")
            self._routing_weights[(parts[0], parts[0])] = v


def build_five_tool_suite() -> ToolRegistry:
    return ToolRegistry()
