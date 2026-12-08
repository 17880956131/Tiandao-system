
import time
import random
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from common.L1_0_definitions.brand import get_logger


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
@dataclass
class DreamFrame:
    timestamp: float
    stage: str
    content_raw: np.ndarray
    content_text: str
    source: str
    temperature: float
    energy: float
    entropy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "stage": self.stage,
            "content_norm": float(np.linalg.norm(self.content_raw)),
            "content_text": self.content_text[:200],
            "source": self.source,
            "temperature": round(self.temperature, 3),
            "energy": round(self.energy, 3),
            "entropy": round(self.entropy, 3),
        }


class DreamTopology(BaseModule):
    """梦境拓扑 — 128维潜在空间上的随机游走导航"""

    def __init__(self, dims: int = 128, resolution: float = 0.1):
        self._dims = dims
        self._resolution = resolution
        self._landmarks: Dict[str, np.ndarray] = {}
        self._trails: List[np.ndarray] = []
        self._current: np.ndarray = np.zeros(dims)
        self._step_count: int = 0

    @property
    def dims(self) -> int:
        return self._dims

    @property
    def current_position(self) -> np.ndarray:
        return self._current.copy()

    def seed_landmark(self, name: str, vector: np.ndarray) -> None:
        if len(vector) != self._dims:
            vector = np.resize(vector, self._dims)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        self._landmarks[name] = vector

    def get_random_position(self) -> np.ndarray:
        pos = np.random.randn(self._dims) * self._resolution
        norm = np.linalg.norm(pos)
        if norm > 0:
            pos = pos / norm
        self._current = pos
        return pos.copy()

    def navigate(self, position: np.ndarray,
                 noise_scale: float = 0.3,
                 toward: Optional[Tuple[str, float]] = None) -> np.ndarray:
        if len(position) != self._dims:
            position = np.resize(position, self._dims)
        noise = np.random.randn(self._dims) * self._resolution * noise_scale
        step = position + noise
        if toward:
            landmark_name, pull = toward
            if landmark_name in self._landmarks:
                direction = self._landmarks[landmark_name] - position
                step = step + direction * pull * self._resolution
        norm = np.linalg.norm(step)
        if norm > 0:
            step = step / norm
        self._current = step
        self._trails.append(step.copy())
        if len(self._trails) > 200:
            self._trails.pop(0)
        self._step_count += 1
        return step.copy()

    def inject(self, vector: np.ndarray, strength: float = 0.5) -> np.ndarray:
        if len(vector) != self._dims:
            vector = np.resize(vector, self._dims)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        self._current = self._current * (1 - strength) + vector * strength
        new_norm = np.linalg.norm(self._current)
        if new_norm > 0:
            self._current = self._current / new_norm
        return self._current.copy()

    def get_trail_similarity(self) -> float:
        if len(self._trails) < 2:
            return 1.0
        return float(np.mean([
            np.dot(self._trails[i], self._trails[i + 1])
            for i in range(min(len(self._trails) - 1, 20))
        ]))

    def reset(self) -> None:
        self._current = np.zeros(self._dims)
        self._trails.clear()
        self._step_count = 0


class DreamGenerator(BaseModule):
    """
    梦境生成器 — 梦境模式执行引擎。

    五阶段梦境循环：
      1. 阻断感知 → 传感器输入置零/白噪声
      2. 记忆回放 → 从天牢(情景记忆)随机采样片段注入
      3. 跨模态随机游走 → 知识图谱自由联想 + 脑洞引擎发散
      4. 认知演化 → 温度调制下的自主动力学
      5. 内容解码 → 将内部状态转译为文本

    用法:
      gen = DreamGenerator()
      gen.start_sleep(temperature=1.3, duration_seconds=30)
      for frame in gen.run_dream_cycle():
          print(frame.content_text)
      gen.stop_sleep()
    """

    def __init__(self):
        self._topology = DreamTopology()
        self._dream_log: List[DreamFrame] = []
        self._sleep_stage: str = "awake"
        self._temperature: float = 1.0
        self._base_temperature: float = 1.0
        self._energy: float = 0.7
        self._entropy: float = 0.2
        self._dream_enabled: bool = True   # [P573-fix] 本能设计：默认开启，避免 L6 活着断点
        self._last_cycle_time: float = 0
        self._cycle_interval: float = 0.5
        self._cycle_count: int = 0

        self._saved_state: Optional[Dict[str, Any]] = None
        self._episodic_memory = None
        self._knowledge_graph = None
        self._brainstorm_engine = None
        self._sensor_pool = None
        self._nl_decoder = None

    def bind_episodic_memory(self, memory) -> None:
        self._episodic_memory = memory

    def bind_knowledge_graph(self, kg) -> None:
        self._knowledge_graph = kg

    def bind_brainstorm_engine(self, engine) -> None:
        self._brainstorm_engine = engine

    def bind_sensor_pool(self, pool) -> None:
        self._sensor_pool = pool

    def bind_nl_decoder(self, decoder) -> None:
        self._nl_decoder = decoder

    @property
    def sleep_stage(self) -> str:
        return self._sleep_stage

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def is_dreaming(self) -> bool:
        return self._dream_enabled

    def start_sleep(self, temperature: float = 1.2,
                    duration_seconds: float = 60) -> Dict[str, Any]:
        self._save_awake_state()
        self._temperature = max(0.5, min(3.0, temperature))
        self._base_temperature = self._temperature
        self._sleep_stage = "NREM"
        self._dream_enabled = True
        self._last_cycle_time = time.time()
        self._cycle_count = 0
        self._dream_log.clear()
        self._topology.reset()
        self._block_perception(blocked=True)
        self._topology.get_random_position()
        return {
            "status": "sleep_started",
            "stage": self._sleep_stage,
            "temperature": self._temperature,
            "duration_s": duration_seconds,
        }

    def stop_sleep(self) -> Dict[str, Any]:
        self._dream_enabled = False
        self._sleep_stage = "awake"
        self._temperature = 1.0
        self._block_perception(blocked=False)
        self._restore_awake_state()
        return {
            "status": "sleep_stopped",
            "stage": self._sleep_stage,
            "total_cycles": self._cycle_count,
            "total_dreams": len(self._dream_log),
        }

    def dream_cycle(self) -> Optional[DreamFrame]:
        if not self._dream_enabled:
            return None
        now = time.time()
        if now - self._last_cycle_time < self._cycle_interval:
            return None
        self._last_cycle_time = now
        self._cycle_count += 1

        self._update_sleep_stage()
        self._modulate_temperature()
        self._evolve_cognitive_state()

        source = "internal_drift"

        memory_vec = self._sample_memory()
        if memory_vec is not None:
            self._topology.inject(memory_vec, strength=0.15 * self._temperature)
            source = "memory_replay"

        kg_vec = self._walk_knowledge_graph()
        if kg_vec is not None:
            self._topology.inject(kg_vec, strength=0.10 * self._temperature)
            if source == "internal_drift":
                source = "knowledge_walk"
            else:
                source = "memory_walk_blend"

        idea_vec = self._diverge_brainstorm()
        if idea_vec is not None:
            self._topology.inject(idea_vec, strength=0.08 * self._temperature)
            source = source + "_brainstorm"

        noise_scale = 0.3 + 0.5 * (self._temperature - 1.0) * self._entropy
        content_vec = self._topology.navigate(
            self._topology.current_position, noise_scale=noise_scale)

        content_text = self._decode_content(content_vec)

        frame = DreamFrame(
            timestamp=now,
            stage=self._sleep_stage,
            content_raw=content_vec.copy(),
            content_text=content_text,
            source=source,
            temperature=self._temperature,
            energy=self._energy,
            entropy=self._entropy,
        )
        self._dream_log.append(frame)
        if len(self._dream_log) > 200:
            self._dream_log.pop(0)
        return frame

    def run_dream_cycle(self, cycles: int = None,
                        duration_seconds: float = None):
        if not self._dream_enabled:
            self.start_sleep()
        start = time.time()
        count = 0
        while True:
            if cycles is not None and count >= cycles:
                break
            if (duration_seconds is not None
                    and time.time() - start >= duration_seconds):
                break
            frame = self.dream_cycle()
            if frame is not None:
                count += 1
                yield frame
            time.sleep(0.05)

    def consolidate_memory(self,
                           memories: List[Any] = None) -> List[Dict[str, Any]]:
        if memories is None:
            if self._episodic_memory and hasattr(
                    self._episodic_memory, 'episodes'):
                memories = self._episodic_memory.episodes[-20:]
            else:
                recent_dreams = self._dream_log[-10:]
                return [{
                    "content": d.content_text[:80],
                    "reinforcement": 1.0 + random.gauss(0, 0.08),
                } for d in recent_dreams]
        reinforced: List[Dict[str, Any]] = []
        for m in memories[-15:]:
            noise = random.gauss(0, 0.05 * self._temperature)
            reinforced.append({
                "content": (m.event_summary if hasattr(m, 'event_summary')
                            else str(m)[:100]),
                "reinforcement": 1.0 + noise,
                "dream_epoch": self._cycle_count,
            })
        return reinforced

    def get_dream_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        return [f.to_dict() for f in self._dream_log[-limit:]]

    def get_dream_status(self) -> Dict[str, Any]:
        text_samples = [f.content_text[:60] for f in self._dream_log[-5:]
                        if f.content_text]
        return {
            "stage": self._sleep_stage,
            "dreaming": self._dream_enabled,
            "temperature": round(self._temperature, 3),
            "energy": round(self._energy, 3),
            "entropy": round(self._entropy, 3),
            "dreams_count": len(self._dream_log),
            "cycles": self._cycle_count,
            "trail_similarity": round(self._topology.get_trail_similarity(), 3),
            "recent_dreams": text_samples,
        }

    def _save_awake_state(self) -> None:
        self._saved_state = {
            "temperature": self._temperature,
            "energy": self._energy,
            "entropy": self._entropy,
            "stage": "awake",
            "position": self._topology.current_position.copy(),
        }

    def _restore_awake_state(self) -> None:
        if self._saved_state:
            self._temperature = self._saved_state.get(
                "temperature", self._temperature)
            self._energy = self._saved_state.get("energy", self._energy)
            self._entropy = self._saved_state.get("entropy", self._entropy)

    def _block_perception(self, blocked: bool) -> None:
        if blocked:
            self._topology.seed_landmark(
                "white_noise",
                np.random.randn(self._topology.dims))
        if self._sensor_pool and hasattr(self._sensor_pool, 'active'):
            try:
                self._sensor_pool.active = not blocked
            except Exception as e:
                _logger.debug("_block_perception 执行失败: %s", e)
                import traceback; import logging
                get_logger("dream").debug('skip: %s', traceback.format_exc()[-120:])
    def _update_sleep_stage(self) -> None:
        if self._cycle_count % 6 == 0:
            self._sleep_stage = "REM" if self._sleep_stage == "NREM" else "NREM"

    def _modulate_temperature(self) -> None:
        if self._sleep_stage == "REM":
            self._temperature = self._base_temperature + 0.2 * np.sin(
                self._cycle_count * 0.3)
        else:
            self._temperature = self._base_temperature - 0.15
        self._temperature = max(0.5, min(3.0, self._temperature))

    def _evolve_cognitive_state(self) -> None:
        decay_rate = 0.002 * self._temperature
        self._energy = max(0.1, self._energy - decay_rate)
        if self._sleep_stage == "REM":
            self._entropy = min(0.95, self._entropy + 0.015 * self._temperature)
        else:
            self._entropy = max(0.05, self._entropy - 0.01)

    def _sample_memory(self) -> Optional[np.ndarray]:
        if self._episodic_memory is None:
            return None
        try:
            if hasattr(self._episodic_memory, 'sample'):
                episodes = self._episodic_memory.sample(1)
            elif hasattr(self._episodic_memory, 'episodes'):
                all_ep = self._episodic_memory.episodes
                if not all_ep:
                    return None
                episodes = [random.choice(all_ep)]
            else:
                return None
            if not episodes:
                return None
            ep = episodes[0]
            if hasattr(ep, 'state_vector'):
                vec = np.array(ep.state_vector, dtype=np.float64)
            elif isinstance(ep, dict):
                vec = np.random.randn(128).astype(np.float64)
            else:
                vec = np.random.randn(128).astype(np.float64)
            return vec.flatten()
        except Exception as e:
            _logger.warning("_sample_memory 执行失败: %s", e)
            return None

    def _walk_knowledge_graph(self) -> Optional[np.ndarray]:
        if self._knowledge_graph is None:
            return None
        try:
            nodes = None
            if hasattr(self._knowledge_graph, 'get_all_nodes'):
                nodes = self._knowledge_graph.get_all_nodes()
            if not nodes:
                return None
            start_node = random.choice(nodes)
            walk_nodes = [start_node]
            current = start_node
            for _ in range(random.randint(1, 4)):
                edges = None
                if hasattr(self._knowledge_graph, 'get_edges'):
                    edges = self._knowledge_graph.get_edges(current)
                if not edges:
                    break
                edge = random.choice(edges)
                next_node = (edge[1] if edge[0] == current
                             else edge[0] if len(edge) > 1 else None)
                if next_node is None:
                    break
                walk_nodes.append(next_node)
                current = next_node
            seed_val = hash("→".join(str(n)[:20] for n in walk_nodes))
            rng = random.Random(seed_val)
            vec = np.array(
                [rng.random() * 2 - 1 for _ in range(self._topology.dims)],
                dtype=np.float64)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec
        except Exception as e:
            _logger.warning("_walk_knowledge_graph 执行失败: %s", e)
            return None

    def _diverge_brainstorm(self) -> Optional[np.ndarray]:
        if self._brainstorm_engine is None:
            return None
        try:
            signal = {"entropy": self._entropy, "temperature": self._temperature}
            result = None
            if hasattr(self._brainstorm_engine, 'run'):
                result = self._brainstorm_engine.run(
                    curiosity_signal=signal, num=3)
            if not result or not isinstance(result, dict):
                return None
            ideas = result.get("ideas", [])
            if not ideas:
                return None
            idx = random.randint(0, len(ideas) - 1)
            concept = ideas[idx].get("concept", f"idea_{idx}")
            seed_val = hash(concept)
            rng = random.Random(seed_val)
            vec = np.array(
                [rng.random() * 2 - 1 for _ in range(self._topology.dims)],
                dtype=np.float64)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec
        except Exception as e:
            _logger.warning("_diverge_brainstorm 执行失败: %s", e)
            return None

    def _decode_content(self, content_vec: np.ndarray) -> str:
        if self._nl_decoder is not None:
            try:
                if hasattr(self._nl_decoder, 'decode'):
                    return self._nl_decoder.decode(content_vec)
            except Exception as e:
                _logger.debug("_decode_content 执行失败: %s", e)
                import traceback; import logging
                get_logger("dream").debug('skip: %s', traceback.format_exc()[-120:])
        norm_val = float(np.linalg.norm(content_vec))
        dominant_dim = int(np.argmax(np.abs(content_vec)))
        dim_sign = "正" if content_vec[dominant_dim] > 0 else "负"
        dream_words = [
            "光", "影", "水", "火", "风", "山", "林", "星", "月", "云",
            "梦", "雾", "花", "海", "空", "路", "声", "色", "门", "桥",
            "回", "转", "浮", "沉", "升", "降", "聚", "散", "明", "暗",
        ]
        idx1 = abs(hash(str(dominant_dim) + "a")) % len(dream_words)
        idx2 = (dominant_dim * 7 + int(self._cycle_count)) % len(dream_words)
        idx3 = int(norm_val * 100) % len(dream_words)
        stage_mark = "~" if self._sleep_stage == "NREM" else "≈"
        return (f"[{self._sleep_stage}] {stage_mark}{dream_words[idx1]}"
                f"→{dream_words[idx2]}→{dream_words[idx3]}"
                f" {stage_mark} [{dim_sign}{dominant_dim}]")
