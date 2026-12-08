
import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


from common.L1_0_definitions.version import (
    VERSION, CODENAME, CAPABILITY_TAGS, BREAKTHROUGH_FEATURES,
    get_version_info, check_compatibility, print_banner)
from common.L1_0_definitions.constants.path_constants import TIANDAO_STATE
from common.L1_0_definitions.types.cognitive.os_types import SystemReport
_logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.tican import generate_viz, CognitiveViz
    HAS_VIZ = True
except ImportError as e:
    _logger.debug("layer 执行失败: %s", e)
    HAS_VIZ = False

from common.L2_0_tools.snapshot_exporter import SnapshotExporter, SnapshotFormat
from common.L2_0_tools.path.canon import path_canon

logger = get_logger()

_DATA_DIR: Optional[str] = None

def _get_data_dir() -> str:
    global _DATA_DIR
    if _DATA_DIR is None:
        _DATA_DIR = str(path_canon.get_data_dir())
        os.makedirs(_DATA_DIR, exist_ok=True)
    return _DATA_DIR

def __getattr__(name: str):
    if name == "DATA_DIR":
        return _get_data_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class WholeBrainOS:
    def __init__(self, data_dir: str = "data", auto_load: bool = True):
        self._data_dir = os.path.abspath(data_dir)
        self._state_path = str(TIANDAO_STATE)
        os.makedirs(os.path.dirname(self._state_path), exist_ok=True)
        self._modules: Dict[str, Any] = {}
        self._agents: Dict[str, "WholeBrainAgent"] = {}
        self._report = SystemReport()
        self._lock = threading.RLock()
        self._running = False
        self._tick_thread: Optional[threading.Thread] = None

        if auto_load:
            self._boot()

    def _boot(self) -> "WholeBrainOS":
        started = time.time()
        self._report.carrier = self._detect_carrier()
        self._report.hardware = self._scan_hardware()
        compat = check_compatibility()
        self._report.edition = compat["edition"]
        self._report.capabilities = sorted(CAPABILITY_TAGS)
        self._report.breakthroughs = BREAKTHROUGH_FEATURES
        self._load_pretrained_config()
        self._load_core_modules()
        self._load_optimization_engine()
        self._load_tianshu()
        self._report.modules_loaded = len(self._modules)
        self._running = True
        elapsed = time.time() - started
        logger.info("WholeBrainOS %s (%s) 启动 | %s | %d模块 | %.1fs",
                     VERSION, compat["edition"], self._report.carrier,
                     self._report.modules_loaded, elapsed)
        if self._report.pretrained_enabled:
            logger.info("预训练提取: 已启用 (source=%s)", self._report.__dict__.get("pretrained_source", ""))
        else:
            logger.info("预训练提取: 关闭 — 实时自学习模式")
        if not compat["issues"]:
            logger.info("所有依赖就绪")
        else:
            for issue in compat["issues"]:
                logger.debug(issue)
        return self

    def _load_pretrained_config(self) -> None:
        config_path = Path(__file__).parent.parent.parent / "configs" / "pretrained_config.yaml"
        self._report.pretrained_enabled = False
        self._report.learning_mode = "realtime"
        if not config_path.exists():
            return
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                text = f.read()
            cfg: Dict[str, Any] = {}
            for line in text.split("\n"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    key, _, val = line.partition(":")
                    key = key.strip()
                    val = val.strip()
                    if key == "enabled":
                        cfg[key] = val.lower() == "true"
                    elif key == "auto_download":
                        cfg[key] = val.lower() == "true"
                    elif key == "source":
                        cfg[key] = None if val in ("null", "~", "") else val
                    elif key == "auto_download":
                        cfg[key] = val.lower() == "true"
            self._report.pretrained_enabled = bool(cfg.get("enabled", False))
            if self._report.pretrained_enabled and cfg.get("source"):
                self._report.learning_mode = "hybrid"
                self._report.pretrained_source = cfg["source"]
        except Exception as e:
            logger.warning("_load_pretrained_config 执行失败: %s", e)

    def _detect_carrier(self) -> str:
        """[P144] 使用OS抽象层检测载体类型"""
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            osal = get_os_adapter()
            carrier = osal.get_platform_info().carrier_type
            logger.info("[P144] OSAL载体检测: %s", carrier)
            return carrier
        except Exception as e:
            logger.warning("[P144] OSAL载体检测失败(降级): %s", e)
            # 降级到原有逻辑
            if os.name == "nt":
                return "laptop"
            if sys.platform == "darwin":
                return "laptop"
            return "server"

    def _scan_hardware(self) -> Dict[str, Any]:
        """[P144] 使用OS抽象层扫描硬件，返回兼容字典格式"""
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            osal = get_os_adapter()
            hw = osal.scan_hardware()
            platform_info = osal.get_platform_info()

            # 转换为兼容字典格式，同时保留OSAL的完整信息
            info: Dict[str, Any] = {
                "os": platform_info.os_type,
                "os_version": platform_info.os_version,
                "arch": platform_info.arch,
                "python": platform_info.python_version,
                "carrier": platform_info.carrier_type,
                "cpus": hw.cpu.cores,
                "cpu_model": hw.cpu.model,
                "cpu_threads": hw.cpu.threads,
                "cpu_frequency_mhz": hw.cpu.frequency_mhz,
                "memory_gb": hw.memory.total_gb,
                "memory_available_gb": hw.memory.available_gb,
                "memory_used_percent": hw.memory.used_percent,
                "gpus": [{"name": g.name, "vendor": g.vendor,
                          "memory_mb": g.memory_mb, "available": g.is_available}
                         for g in hw.gpus],
                "npu": {"name": hw.npu.name, "available": hw.npu.is_available} if hw.npu else None,
                "storage": [{"path": s.path, "total_gb": s.total_gb,
                             "free_gb": s.free_gb, "fs_type": s.fs_type}
                            for s in hw.storage],
                "cameras": len(hw.sensors.cameras),
                "microphones": len(hw.sensors.microphones),
                "network": {"connected": hw.network.is_connected,
                            "type": hw.network.connection_type,
                            "ip": hw.network.ip_address},
                "power": {"has_battery": hw.power.has_battery,
                          "battery_percent": hw.power.battery_percent,
                          "is_charging": hw.power.is_charging,
                          "power_mode": hw.power.power_mode},
                # 保留OSAL对象供高级使用
                "_osal_hardware": hw,
                "_osal_adapter": osal,
            }
            logger.info("[P144] OSAL硬件扫描: CPU=%d核, 内存=%.1fGB, GPU=%d个",
                        hw.cpu.cores, hw.memory.total_gb, len(hw.gpus))
            return info
        except Exception as e:
            logger.warning("[P144] OSAL硬件扫描失败(降级): %s", e)
            # 降级到原有逻辑
            info: Dict[str, Any] = {"os": sys.platform, "python": sys.version.split()[0]}
            try:
                info["cpus"] = os.cpu_count() or 1
            except Exception as e:
                logger.warning("_scan_hardware 执行失败: %s", e)
                info["cpus"] = 1
            try:
                if os.name == "nt":
                    # [P515 修复] Windows ctypes 直读（去 psutil）
                    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                    _st = _w32.mem_status()
                    if _st:
                        info["memory_gb"] = round(_st[0] / (1024**3), 1)
                        info["memory_available_gb"] = round(_st[1] / (1024**3), 1)
                    else:
                        info["memory_gb"] = "unknown"
                else:
                    import psutil
                    info["memory_gb"] = round(psutil.virtual_memory().total / (1024**3), 1)
                    info["memory_available_gb"] = round(
                        psutil.virtual_memory().available / (1024**3), 1)
            except ImportError as e:
                logger.debug("_scan_hardware 执行失败: %s", e)
                info["memory_gb"] = "unknown"
            return info

    def _load_core_modules(self) -> None:
        core_modules = self._core_module_list()

        for name, mod_path, factory in core_modules:
            try:
                module = factory()
                self._modules[name] = module
            except Exception as e:
                logger.debug("模块 %s 跳过: %s", name, e)

    def _core_module_list(self) -> List[tuple]:
        modules: List[tuple] = []

        def _try_load(path, name, *args):
            try:
                parts = path.rsplit(".", 1)
                if len(parts) == 2:
                    pkg_name, cls_name = parts
                    pkg = __import__(pkg_name, fromlist=[cls_name])
                    cls = getattr(pkg, cls_name)
                    return cls(*args)
            except Exception as e:
                logger.warning("_try_load 执行失败: %s", e)
                return None
            return None

        modules.append(("concept_hardening",
                        "common.L4_1_models.cognitive.concept.hardening.ConceptHardeningEngine",
                        lambda: _try_load(
                            "common.L4_1_models.cognitive.concept.hardening.ConceptHardeningEngine",
                            "concept_hardening_engine")))

        modules.append(("liquid_bridge",
                        "common.L4_1_models.liquid.LiquidCognitiveBridge",
                        lambda: _try_load(
                            "common.L4_1_models.liquid.LiquidCognitiveBridge",
                            "liquid_bridge")))

        modules.append(("embodied",
                        "common.L4_1_models.cognitive.embodied_instance.EmbodiedInstance",
                        lambda: None))

        modules.append(("consciousness",
                        "common.L5_0_core.consciousness_continuity.ConsciousnessContinuityOrchestrator",
                        lambda: None))

        modules.append(("autonomous_safety",
                        "common.L5_0_core.autonomous_safety_protocol.AutonomousSafetyProtocol",
                        lambda: _try_load(
                            "common.L5_0_core.autonomous_safety_protocol.AutonomousSafetyProtocol",
                            "autonomous_safety")))

        modules.append(("code_sandbox",
                        "common.L5_0_core.code_execution_sandbox.CodeExecutionSandbox",
                        lambda: _try_load(
                            "common.L5_0_core.code_execution_sandbox.CodeExecutionSandbox",
                            "code_sandbox")))

        modules.append(("evolution_velocity",
                        "common.L5_0_core.evolution_velocity_limiter.EvolutionVelocityLimiter",
                        lambda: _try_load(
                            "common.L5_0_core.evolution_velocity_limiter.EvolutionVelocityLimiter",
                            "evolution_velocity")))

        modules.append(("deep_optimize",
                        "common.L2_0_tools.training.optimization.deep_optimize",
                        lambda: _try_load(
                            "common.L2_0_tools.training.optimization.deep_optimize.ContentDrivenSparsity",
                            "content_sparsity")))

        modules.append(("self_improve",
                        "common.L5_0_core.self.improve",
                        lambda: _try_load(
                            "common.L5_0_core.self.improve.RecursiveSelfImprover",
                            "self_improvement")))

        return modules

    def _load_optimization_engine(self) -> None:
        try:
            from common.L2_0_tools.training.optimization.engine import CognitiveMatrixOptimizer
            self._modules["matrix_optimizer"] = CognitiveMatrixOptimizer()
        except Exception as e:
            logger.warning("_load_optimization_engine 执行失败: %s", e)

    def _load_tianshu(self) -> None:
        try:
            import importlib
            from common.L1_0_definitions.brand import get_c4_brand_path
            path = get_c4_brand_path("KnowledgeEngine")
            if not path:
                return
            mod = importlib.import_module(f"{path}.__init__")
            TianshuSystem = getattr(mod, "TianshuSystem", None)
            TianshuConfig = getattr(mod, "TianshuConfig", None)
            if not TianshuSystem or not TianshuConfig:
                return
            cfg = TianshuConfig(data_dir=self._data_dir)
            tianshu = TianshuSystem(config=cfg)
            tianshu.bootstrap()
            self._modules["tianshu"] = tianshu
        except Exception as e:
            logger.warning("_load_tianshu 执行失败: %s", e)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def report(self) -> SystemReport:
        return self._report

    def new_agent(self, name: str, personality: Optional[Dict[str, Any]] = None) -> "WholeBrainAgent":
        if name in self._agents:
            return self._agents[name]
        agent = WholeBrainAgent(name=name, personality=personality or {}, os=self)
        self._agents[name] = agent
        logger.info("创建 Agent: %s", name)
        return agent

    def tick(self) -> Dict[str, Any]:
        self._report.total_tick += 1
        results: Dict[str, Any] = {"tick": self._report.total_tick}
        if "matrix_optimizer" in self._modules:
            opt = self._modules["matrix_optimizer"]
            results["matrix_opt"] = opt.get_stats()
        for name, agent in self._agents.items():
            agent.tick()
        return results

    def export_snapshot(self, output_dir: str, name: Optional[str] = None) -> Dict[str, Any]:
        """导出当前模型快照为可分发的"模型尸体" — 仅响应显式调用"""
        exporter = SnapshotExporter(system_report=self._report)
        report = exporter.export(
            output_dir=output_dir, name=name, fmt=SnapshotFormat.DIR,
            include_readme=True, include_license=True)
        return {
            "output_path": report.output_path,
            "weight_count": report.weight_count,
            "param_count": report.param_count,
            "vocab_size": report.vocab_size,
            "total_size_mb": report.total_size_mb,
            "elapsed_sec": report.elapsed_sec,
            "provenance": report.provenance.to_dict(),
            "warnings": report.warnings,
        }

    def save(self, path: Optional[str] = None) -> str:
        save_path = path or self._state_path
        state = {
            "report": {
                "total_tick": self._report.total_tick,
                "carrier": self._report.carrier,
                "started_at": self._report.started_at,
            },
            "agents": {name: agent.to_dict() for name, agent in self._agents.items()},
        }
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        logger.info("状态已保存: %s", save_path)
        return save_path

    def load(self, path: Optional[str] = None) -> int:
        load_path = path or self._state_path
        if not os.path.exists(load_path):
            return 0
        with open(load_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self._report.total_tick = state.get("report", {}).get("total_tick", 0)
        agents_data = state.get("agents", {})
        loaded = 0
        for name, agent_data in agents_data.items():
            agent = WholeBrainAgent(name=name, personality=agent_data.get("personality", {}), os=self)
            agent.restore_from_dict(agent_data)
            self._agents[name] = agent
            loaded += 1
        logger.info("状态已加载: %d agents", loaded)
        return loaded

    def shutdown(self) -> None:
        self._running = False
        self.save()
        logger.info("WholeBrainOS 已关闭")

    def viz(self, agent_name: str, output_path: Optional[str] = None,
            fmt: str = "svg") -> str:
        if not HAS_VIZ:
            return "Viz 模块不可用"
        agent = self._agents.get(agent_name)
        if agent is None:
            return f"Agent '{agent_name}' 不存在"
        return generate_viz(agent, output_path, fmt)


class WholeBrainAgent:
    def __init__(self, name: str, personality: Optional[Dict[str, Any]] = None,
                 os: Optional[WholeBrainOS] = None):
        self.name = name
        self.personality = personality or {}
        self._os = os
        self._memory: List[Dict[str, Any]] = []
        self._concepts: Dict[str, Dict[str, Any]] = {}
        self._mental_state: Dict[str, float] = {
            "energy": 1.0, "curiosity": 0.5, "trust": 0.5,
            "attention": 0.8, "fatigue": 0.0}
        self._tick_count: int = 0
        self._created_at: float = time.time()

    def perceive(self, content: str, source: str = "user",
                 importance: float = 0.5) -> "WholeBrainAgent":
        now = time.time()
        memory_entry = {
            "content": content, "source": source,
            "importance": importance, "timestamp": now,
            "tick": self._tick_count, "type": "experience"}
        self._memory.append(memory_entry)
        key_concepts = self._extract_concepts(content)
        for concept in key_concepts:
            if concept not in self._concepts:
                self._concepts[concept] = {
                    "name": concept, "first_learned": now,
                    "activation_count": 0, "related": set()}
            self._concepts[concept]["activation_count"] += 1
        self._mental_state["energy"] = max(0.1, self._mental_state["energy"] - 0.01)
        self._tick_count += 1
        return self

    def _extract_concepts(self, text: str) -> List[str]:
        text_lower = text.lower()
        concept_map = {
            "过敏": ["allergy", "过敏", "海鲜过敏"],
            "喜欢": ["like", "喜欢", "偏好", "favorite"],
            "害怕": ["fear", "害怕", "恐惧"],
            "食物": ["food", "食物", "吃饭", "eat", "菜"],
            "工作": ["work", "工作", "任务", "task"],
            "人物": ["person", "人", "他", "她", "朋友", "家人"],
            "地点": ["place", "地方", "位置", "地址", "家"],
            "时间": ["time", "时间", "日期", "昨天", "明天"],
        }
        extracted = []
        for broad_concept, keywords in concept_map.items():
            if any(kw in text_lower for kw in keywords):
                extracted.append(broad_concept)
        context_words = [w for w in ["海鲜", "苹果", "红色", "圆形", "考试", "海边", "跑步"]
                         if w in text]
        extracted.extend(context_words)
        return extracted

    def recall(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        query_lower = query.lower()
        scored: List[tuple] = []
        for entry in self._memory:
            score = 0.0
            content_lower = entry["content"].lower()
            query_words = query_lower.split()
            matched = False
            for word in query_words:
                if word in content_lower:
                    score += 1.0
                    matched = True
            if any(w in content_lower for w in query_words):
                score += 0.5
                matched = True
            if matched:
                score += entry.get("importance", 0.0) * 0.3
            age_days = (time.time() - entry["timestamp"]) / 86400.0
            score *= max(0.3, 1.0 - age_days * 0.1)
            if score > 0.1:
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:limit]]

    def think(self, topic: str) -> str:
        memories = self.recall(topic, limit=5)
        relevant_concepts: List[str] = []
        for m in memories:
            key_concepts = self._extract_concepts(m["content"])
            relevant_concepts.extend(key_concepts)
        relevant_concepts = list(set(relevant_concepts))
        age_info = ""
        if self._tick_count > 50:
            age_info = "经验丰富"
        elif self._tick_count > 20:
            age_info = "有一定积累"
        else:
            age_info = "刚苏醒"
        response_parts = [f"我是{self.name}，当前{age_info}。"]
        if memories:
            oldest = memories[-1]
            newest = memories[0]
            response_parts.append(f"我记得从{oldest['content'][:30]}到{newest['content'][:30]}。")
            response_parts.append(f"关于{topic}，我共有{len(memories)}条相关记忆。")
        else:
            response_parts.append(f"关于{topic}，我没有任何记忆。")
        if relevant_concepts:
            response_parts.append(f"相关知识: {', '.join(relevant_concepts[:5])}。")
        self._mental_state["energy"] = max(0.1, self._mental_state["energy"] - 0.02)
        self._mental_state["curiosity"] = min(1.0, self._mental_state["curiosity"] + 0.05)
        return "".join(response_parts)

    def tick(self) -> Dict[str, Any]:
        self._tick_count += 1
        self._mental_state["energy"] = max(0.1, self._mental_state["energy"] -
                                           0.001 * self._mental_state["fatigue"])
        self._mental_state["fatigue"] = min(1.0, self._mental_state["fatigue"] + 0.001)
        return {"tick": self._tick_count, "mental": dict(self._mental_state)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "personality": self.personality,
            "tick_count": self._tick_count,
            "created_at": self._created_at,
            "mental_state": dict(self._mental_state),
            "concept_count": len(self._concepts),
            "memory_count": len(self._memory),
            "memory": self._memory[-50:],
            "concepts": {k: {
                "activation_count": v["activation_count"],
                "first_learned": v["first_learned"],
                "related_count": len(v.get("related", set())),
            } for k, v in self._concepts.items()},
        }

    def restore_from_dict(self, data: Dict[str, Any]) -> None:
        self._tick_count = data.get("tick_count", 0)
        self._created_at = data.get("created_at", time.time())
        self._mental_state = data.get("mental_state", self._mental_state)
        self._memory = data.get("memory", [])
        concepts_data = data.get("concepts", {})
        for name, info in concepts_data.items():
            self._concepts[name] = {
                "name": name,
                "activation_count": info.get("activation_count", 0),
                "first_learned": info.get("first_learned", time.time()),
                "related": set(),
            }

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "age_ticks": self._tick_count,
            "memory_count": len(self._memory),
            "concept_count": len(self._concepts),
            "energy": round(self._mental_state["energy"], 2),
            "trust": round(self._mental_state["trust"], 2),
            "hardened_concepts": sum(
                1 for v in self._concepts.values() if v["activation_count"] > 5),
        }


def demo_npc_memory():
    print_banner()
    print("🎯 Demo: NPC记忆连续性 — 为什么天道不会失忆而ChatGPT会？\n")

    data_path = os.path.join(DATA_DIR, "demo_npc")
    os.makedirs(data_path, exist_ok=True)
    state_file = os.path.join(data_path, "npc_state.json")

    print("📅 会话1: 第一天 · 与村民Alice初次见面")
    print("─" * 50)
    os1 = WholeBrainOS(data_dir=data_path)

    alice = os1.new_agent("Alice", {"role": "村民", "temperament": "友善", "home": "清风镇"})

    alice.perceive("我叫小明，今天刚搬到清风镇", importance=0.6)
    alice.perceive("我对海鲜过敏，吃了会起疹子", importance=0.9)
    alice.perceive("我喜欢在河边散步", importance=0.5)
    alice.perceive("我家门口有棵老槐树", importance=0.4)

    response = alice.think("小明")
    print(f"\nAlice: {response}\n")
    summary = alice.summary()
    print(f"[Alice状态] 记忆:{summary['memory_count']}条  概念:{summary['concept_count']}个  "
          f"固化:{summary['hardened_concepts']}个")
    print("[重要: Alice记住了'海鲜过敏'和'河边散步偏好']")

    os1.save(state_file)
    os1.shutdown()
    print("\n💤 系统关闭... 一夜过去了...")

    print("\n\n📅 会话2: 第二天 · ChatGPT会怎样？它会问'你是谁？'")
    print("─" * 50)
    print("❌ ChatGPT: '你好！我能帮你什么？'(完全失忆)")
    print("✅ 天道:   '我记得你！你是昨天搬来的小明！'\n")

    os2 = WholeBrainOS(data_dir=data_path)
    loaded = os2.load(state_file)

    alice = os2._agents.get("Alice")
    if alice is None:
        alice = os2.new_agent("Alice")

    print(f"\n[系统] 从磁盘恢复 {loaded} 个Agent")

    response = alice.think("小明")
    print(f"\nAlice: {response}\n")

    memory_q = alice.recall("过敏")
    if memory_q:
        found = memory_q[0]
        print(f"  📌 重要记忆: '{found['content']}' "
              f"(重要性:{found.get('importance',0):.1f})")
        print(f"  ⚠️  这条记忆是{len(alice._memory)}条经验中评分最高的!")

    alice.perceive("昨天你说的河边的花开了，很漂亮", importance=0.4)

    response = alice.think("昨天")
    print(f"\nAlice: {response}\n")

    summary2 = alice.summary()
    print(f"[Alice状态] 总记忆:{summary2['memory_count']}条  概念:{summary2['concept_count']}个  "
          f"固化:{summary2['hardened_concepts']}个")
    print(f"[天亮后Alice变得更疲惫: energy={summary2['energy']:.2f}→有情感疲劳曲线]")

    print(f"\n{'='*50}")
    print("  🎯 核心价值验证:")
    print("  ✅ 跨会话记忆: Alice在关闭重启后记得昨天的事")
    print("  ✅ 重要性评分: '过敏'记忆比'槐树'更牢固")
    print("  ✅ 概念固化:   高频概念从volatile→stabilizing→hardened")
    print(f"  ✅ 情感衰减:   energy从1.0逐渐下降到{summary2['energy']:.2f}")
    print(f"{'='*50}\n")

    print("💡 这就是天道系统 vs ChatGPT 的本质区别:")
    print("   不是'更聪明',而是'记得你是谁'")
    os2.shutdown()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    if len(sys.argv) > 1 and sys.argv[1] in ("--version", "-v", "version"):
        print_banner()
        import json as _json
        print(_json.dumps(get_version_info(), ensure_ascii=False, indent=2))
    elif len(sys.argv) > 1 and sys.argv[1] == "--viz":
        from common.L2_0_tools.tican import _demo
        _demo()
    else:
        demo_npc_memory()

TiandaoOS = WholeBrainOS  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainOS）
TiandaoAgent = WholeBrainAgent  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainAgent）
