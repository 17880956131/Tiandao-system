# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""历史时代认知轴 — 穿越时间的认知状态迁移

核心能力:
  1. HistoricalTimeAxis   — 管理年份切换, 加载对应历史知识库(vocab/kg/config)
  2. DualMemory           — 分离真实记忆(real)与历史模拟记忆(historical[year])
  3. HistoricalCognitiveAxis — 统一入口, 桥接时空轴 + 知识图谱

使用场景:
  axis.switch_to_year(1750)
  result = axis.reason("我想去巴黎", year=1750)
  # → "骑马需数日，沿途有驿站"  (18世纪知识)

数据约定:
  data/historical/{year}/vocab.json    — 词汇表及嵌入向量
  data/historical/{year}/kg.db         — SQLite 知识图谱
  data/historical/{year}/config.yaml    — 认知参数配置
"""

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from common.L4_1_models.cognitive.historical.time._types import ERA_PRESETS, HistoricalEraConfig

import numpy as np

from common.L4_0_engines.knowledge.graph.kg.self.builder_builder import KGSelfBuilder
from common.L4_1_models.cognitive.temporal.chronology import Chronology
from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import EpisodicMemory
from common.L4_1_models.cognitive.historical.cognitive.axis import SpatialTemporalIndex


logger = get_logger("historical")


class HistoricalTimeAxis(BaseModule):
    """历史时代时间轴 — 年份切换 + 知识库加载 + 认知参数注入

    内部使用 JDN (儒略日) 存储, 外部 year 参数自动转换
    """

    def __init__(self, base_year: int = 2024,
                  data_root: str = "",
                  state_dim: int = 256,
                  embed_dim: int = 64):
        super().__init__(name='HistoricalTimeAxis')
        self._chronology = None
        self._base_jdn = self._get_chronology().to_jdn(base_year, 1, 1)
        self._current_jdn: int = self._base_jdn
        self.current_era: str = ""
        self._state_dim = state_dim
        self._embed_dim = embed_dim

        if data_root:
            self._data_root = data_root
        else:
            self._data_root = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__))))), "data", "historical")
        os.makedirs(self._data_root, exist_ok=True)

        self._year_data: Dict[int, Dict[str, Any]] = {}
        self._kg_storage: Optional[Any] = None
        self._vocab_manager: Optional[Any] = None
        self._matrix: Optional[Any] = None
        self._spatiotemporal_axis: Optional[Any] = None
        self._working_memory: Optional[Any] = None
        self._lock = threading.RLock()
        self._switch_count: int = 0
        self._switch_history: List[Dict[str, Any]] = []

    def bind_kg(self, kg_storage: Any) -> None:
        self._kg_storage = kg_storage

    def bind_vocab(self, vocab_manager: Any) -> None:
        self._vocab_manager = vocab_manager

    def bind_matrix(self, matrix: Any) -> None:
        self._matrix = matrix

    def bind_spatiotemporal(self, spatiotemporal_axis: Any) -> None:
        self._spatiotemporal_axis = spatiotemporal_axis

    def bind_working_memory(self, working_memory: Any) -> None:
        """[P444修复] 绑定工作记忆对象到双记忆系统。

        与 bind_kg/bind_vocab 风格一致，仅做引用保存 + 防御性校验。
        """
        if working_memory is None:
            return
        self._working_memory = working_memory

    def _get_chronology(self):
        if self._chronology is None:
            self._chronology = Chronology()
        return self._chronology

    @property
    def chronology(self):
        return self._get_chronology()

    @property
    def base_year(self) -> int:
        return self.chronology.to_gregorian(self._base_jdn)[0]

    @property
    def current_year(self) -> int:
        return self.chronology.to_gregorian(self._current_jdn)[0]

    @property
    def current_jdn(self) -> int:
        return self._current_jdn

    def current_year_as(self, era: str = "gregorian") -> Any:
        if era == "huangdi":
            return self.chronology.to_huangdi(self._current_jdn)
        if era == "ganzhi":
            return self.chronology.to_ganzhi(self._current_jdn)
        return self.current_year

    def load_era_config(self, era_name: str) -> Optional[HistoricalEraConfig]:
        return ERA_PRESETS.get(era_name)

    def switch_to_year(self, year: int,
                        era_name: str = "",
                        config: Optional[HistoricalEraConfig] = None
                        ) -> HistoricalEraConfig:
        with self._lock:
            prev_year = self.current_year
            prev_era = self.current_era

            if era_name:
                data = self.load_era_config(era_name)
                if data is not None:
                    self.current_era = era_name
            else:
                data = None

            if data is not None:
                config = data
            elif config is None:
                for name, preset in ERA_PRESETS.items():
                    if abs(preset.year - year) <= 50:
                        config = preset
                        self.current_era = name
                        break
                if config is None:
                    config = HistoricalEraConfig(year=year, label=f"公元{year}年")

            self._current_jdn = self.chronology.to_jdn(year, 1, 1)
            self._apply_config(config)

            if hasattr(self._matrix, '_adapt_for_year'):
                self._matrix._adapt_for_year(config)

            self._switch_count += 1
            self._switch_history.append({
                "from_year": prev_year, "from_era": prev_era,
                "to_year": year, "to_era": self.current_era,
                "timestamp": time.time(), "switch_count": self._switch_count,
            })
            if len(self._switch_history) > 200:
                self._switch_history = self._switch_history[-200:]

            logger.info("时代切换: %d(%s) → %d(%s)",
                        prev_year, prev_era, year, self.current_era)

        return config

    def _apply_config(self, config: HistoricalEraConfig) -> None:
        pass

    def save_era_data(self, year: int, vocab: Optional[Dict] = None,
                       kg_entities: Optional[List] = None,
                       kg_relations: Optional[List] = None,
                       config: Optional[HistoricalEraConfig] = None) -> str:
        era_dir = os.path.join(self._data_root, str(year))
        os.makedirs(era_dir, exist_ok=True)

        if vocab is not None:
            path = os.path.join(era_dir, "vocab.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(vocab, f, ensure_ascii=False, indent=2)

        if kg_entities is not None or kg_relations is not None:
            path = os.path.join(era_dir, "kg.json")
            data = {
                "entities": kg_entities or [],
                "relations": kg_relations or [],
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)

        if config is not None:
            path = os.path.join(era_dir, "config.yaml")
            import yaml
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config.to_dict(), f, allow_unicode=True)

        return era_dir

    def load_era_data(self, year: int) -> Dict[str, Any]:
        era_dir = os.path.join(self._data_root, str(year))
        result: Dict[str, Any] = {"year": year, "path": era_dir}

        vocab_path = os.path.join(era_dir, "vocab.json")
        if os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                result["vocab"] = json.load(f)

        kg_path = os.path.join(era_dir, "kg.json")
        if os.path.exists(kg_path):
            with open(kg_path, "r", encoding="utf-8") as f:
                result["kg"] = json.load(f)

        config_path = os.path.join(era_dir, "config.yaml")
        if os.path.exists(config_path):
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f)
            result["config"] = HistoricalEraConfig.from_dict(raw)

        return result

    def get_current_config(self) -> HistoricalEraConfig:
        for name, preset in ERA_PRESETS.items():
            if preset.year == self.current_year:
                return preset
        return HistoricalEraConfig(year=self.current_year)

    def get_switch_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._switch_history[-limit:]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "base_year": self.base_year,
            "current_year": self.current_year,
            "current_jdn": self._current_jdn,
            "current_era": self.current_era,
            "switch_count": self._switch_count,
            "era_presets_loaded": len(ERA_PRESETS),
            "data_root": self._data_root,
            "last_switches": [h["to_year"] for h in self._switch_history[-5:]],
            "chronology": self.chronology.get_stats(),
        }


class DualMemory(BaseModule):
    """双记忆系统 — 分离真实经历与历史模拟

    self.real: 真实时间线记忆 (今天→明天)
    self.historical[year]: 历史模拟记忆 (18世纪某一天)
    """

    def __init__(self, capacity: int = 10000, state_dim: int = 256,
                  epi_memory_cls: Optional[Any] = None):
        self._capacity = capacity
        self._state_dim = state_dim
        self._lock = threading.RLock()

        if epi_memory_cls is not None:
            self.real = epi_memory_cls(capacity=capacity, state_dim=state_dim)
        else:
            self.real = EpisodicMemory(capacity=capacity, state_dim=state_dim)

        self._historical: Dict[int, Any] = {}
        self._working_memory: Optional[Any] = None

    def get_historical(self, year: int) -> Any:
        with self._lock:
            if year not in self._historical:
                self._historical[year] = EpisodicMemory(
                    capacity=self._capacity, state_dim=self._state_dim)
            return self._historical[year]

    def store_real(self, location: Optional[Tuple[float, float]],
                   state_vector: Optional[np.ndarray],
                   summary: str = "", event_type: str = "",
                   energy: float = 0.0, tick: int = 0) -> Any:
        return self.real.store(
            location=location, state_vector=state_vector,
            summary=summary, event_type=event_type,
            energy=energy, tick=tick)

    def store_historical(self, year: int,
                          location: Optional[Tuple[float, float]],
                          state_vector: Optional[np.ndarray],
                          summary: str = "", event_type: str = "",
                          energy: float = 0.0, tick: int = 0) -> Any:
        memory = self.get_historical(year)
        return memory.store(
            location=location, state_vector=state_vector,
            summary=summary, event_type=event_type,
            energy=energy, tick=tick)

    def recall_real(self, **kwargs) -> List[Any]:
        return self.real.recall(**kwargs)

    def recall_historical(self, year: int, **kwargs) -> List[Any]:
        memory = self.get_historical(year)
        return memory.recall(**kwargs)

    def compare_memories(self, year: int,
                          keyword: str = "",
                          limit: int = 20) -> Dict[str, List[Any]]:
        return {
            "real": self.real.recall_by_summary(keyword, limit=limit),
            f"historical_{year}": self.recall_historical(
                year, limit=limit) if not keyword else self.get_historical(
                year).recall_by_summary(keyword, limit=limit),
        }

    def bind_working_memory(self, working_memory: Any) -> None:
        """[P444修复] 绑定工作记忆对象到双记忆系统。

        仅做引用保存 + 防御性校验，与 HistoricalTimeAxis.bind_* 风格一致。
        """
        if working_memory is None:
            return
        self._working_memory = working_memory

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "real_capacity": self.real._episodes.maxlen,
                "real_len": len(self.real._episodes),
                "historical_eras": list(self._historical.keys()),
                "historical_counts": {
                    y: len(m._episodes) for y, m in self._historical.items()
                },
            }


class HistoricalCognitiveAxisAxisL4(BaseModule):
    """历史时代认知轴 — 统一入口, 联合时空轴+知识图谱进行时代推理

    用法:
        hca = HistoricalCognitiveAxis()
        hca.bind_spatiotemporal(spatiotemporal_axis)
        hca.bind_kg(kg_storage)

        hca.switch_to_era("enlightenment_18c")
        result = hca.simulate_thought("巴黎有什么值得看的地方？")
        # → 18世纪视角的回答
    """

    def __init__(self, data_root: str = "", state_dim: int = 256,
                  embed_dim: int = 64):
        super().__init__(name='HistoricalCognitiveAxis')
        self.historical_axis = HistoricalTimeAxis(
            base_year=2024, data_root=data_root,
            state_dim=state_dim, embed_dim=embed_dim)
        self.dual_memory = DualMemory(
            capacity=5000, state_dim=state_dim)
        self._state_dim = state_dim
        self._embed_dim = embed_dim
        self._spatiotemporal: Optional[Any] = None
        self._kg_builder: Optional[Any] = None
        self._lock = threading.RLock()
        self._simulation_count: int = 0

    def bind_spatiotemporal(self, spatiotemporal_axis: Any) -> None:
        self._spatiotemporal = spatiotemporal_axis
        self.historical_axis.bind_spatiotemporal(spatiotemporal_axis)

    def bind_kg(self, kg_builder: Any) -> None:
        self._kg_builder = kg_builder

    def switch_to_era(self, era_name: str) -> HistoricalEraConfig:
        era = ERA_PRESETS.get(era_name)
        if era is None:
            raise ValueError(f"未知时代: {era_name}, 可用: {list(ERA_PRESETS.keys())}")
        return self.historical_axis.switch_to_year(era.year, era_name=era_name)

    def switch_to_year(self, year: int,
                        config: Optional[HistoricalEraConfig] = None
                        ) -> HistoricalEraConfig:
        return self.historical_axis.switch_to_year(year, config=config)

    def simulate_thought(self, text: str, year: Optional[int] = None,
                          location: Optional[Tuple[float, float]] = None,
                          save_episodic: bool = True) -> Dict[str, Any]:
        with self._lock:
            self._simulation_count += 1

            target_year = year if year is not None else self.historical_axis.current_year
            config = self.historical_axis.get_current_config()

            if year is not None and year != self.historical_axis.current_year:
                self.historical_axis.switch_to_year(year)

            result: Dict[str, Any] = {
                "year": target_year,
                "era": self.historical_axis.current_era,
                "input_text": text[:200],
                "simulation_id": self._simulation_count,
                "base_energy": config.base_energy,
                "attention_decay": config.attention_decay,
                "language_style": config.language_style,
                "knowledge_authority": config.knowledge_authority,
            }

            if self._kg_builder is not None:
                if isinstance(self._kg_builder, KGSelfBuilder):
                    kg_result = self._kg_builder.process_text(
                        text, source=f"historical_{target_year}")
                    result["kg_entities_found"] = kg_result.get("entities_found", 0)
                    result["kg_new_relations"] = kg_result.get("new_relations", 0)

            if save_episodic:
                state_vec = np.zeros(self._state_dim, dtype=np.float32)
                if self._spatiotemporal is not None:
                    try:
                        state_vec = self._spatiotemporal._capture_state()
                    except Exception as e:
                        logger.debug("simulate_thought 执行失败: %s", e)
                        import traceback; import logging
                        get_logger("historical_time_axis").debug('skip: %s', traceback.format_exc()[-120:])
                if target_year == 2024:
                    self.dual_memory.store_real(
                        location=location, state_vector=state_vec,
                        summary=text[:100], event_type="simulated_thought",
                        energy=config.base_energy,
                        tick=self._simulation_count)
                else:
                    self.dual_memory.store_historical(
                        year=target_year, location=location,
                        state_vector=state_vec, summary=text[:100],
                        event_type="simulated_thought",
                        energy=config.base_energy,
                        tick=self._simulation_count)

            return result

    def compare_eras(self, text: str,
                      era_names: List[str],
                      location: Optional[Tuple[float, float]] = None
                      ) -> List[Dict[str, Any]]:
        results = []
        original_year = self.historical_axis.current_year
        for era_name in era_names:
            era = ERA_PRESETS.get(era_name)
            if era is None:
                continue
            r = self.simulate_thought(
                text, year=era.year, location=location, save_episodic=False)
            results.append(r)

        self.historical_axis.switch_to_year(original_year)
        return results

    def reflect_with_history(self, error_text: str,
                              era_names: Optional[List[str]] = None
                              ) -> List[Dict[str, Any]]:
        if era_names is None:
            era_names = ["enlightenment_18c", "industrial_19c", "modern_20c"]

        era_results = self.compare_eras(error_text, era_names)
        modern = self.simulate_thought(
            error_text, year=2024, save_episodic=False)

        reflections = []
        for r in era_results:
            reflections.append({
                "era": r.get("era", ""),
                "year": r["year"],
                "energy": r["base_energy"],
                "authority": r["knowledge_authority"],
                "style": r["language_style"],
                "note": f"从{r['year']}年视角审视此问题",
            })

        return {
            "error_text": error_text[:200],
            "modern_view": modern,
            "historical_views": reflections,
        }

    def learn_from_historical_text(self, text: str, year: int,
                                    source: str = "historical_document"
                                    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {"year": year, "source": source}

        if self._kg_builder is not None:
            if isinstance(self._kg_builder, KGSelfBuilder):
                kg_result = self._kg_builder.process_text(
                    text, source=source)
                result["kg"] = kg_result

        prev_year = self.historical_axis.current_year
        if year != prev_year:
            self.historical_axis.switch_to_year(year)

        if self._spatiotemporal is not None:
            try:
                state_vec = np.zeros(self._state_dim, dtype=np.float32)
                state_vec = self._spatiotemporal._capture_state()
            except Exception as e:
                logger.warning("learn_from_historical_text 执行失败: %s", e)
                state_vec = np.zeros(self._state_dim, dtype=np.float32)
            self.dual_memory.store_historical(
                year=year, location=None, state_vector=state_vec,
                summary=text[:100], event_type="historical_learning",
                energy=0.6, tick=self._simulation_count)

        return result

    def get_era_knowledge(self, year: Optional[int] = None) -> Dict[str, Any]:
        target = year or self.historical_axis.current_year
        config = self.historical_axis.get_current_config()
        return {
            "year": target,
            "era": self.historical_axis.current_era,
            "config": config.to_dict(),
            "memory": {
                "real": len(self.dual_memory.real._episodes),
                "historical": self.dual_memory._historical.get(
                    target, type('', (), {'_episodes': []})())._episodes.__len__()
                if target in self.dual_memory._historical else 0,
            },
            "switch_history": self.historical_axis.get_switch_history(5),
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "historical_axis": self.historical_axis.get_stats(),
            "dual_memory": self.dual_memory.get_stats(),
            "simulation_count": self._simulation_count,
            "available_eras": list(ERA_PRESETS.keys()),
            "state_dim": self._state_dim,
            "embed_dim": self._embed_dim,
        }


def demo_historical():
    print("=" * 60)
    print("  📜 天道系统 - 历史时代认知轴演示")
    print("=" * 60)

    hca = HistoricalCognitiveAxisAxisL4(state_dim=128, embed_dim=32)

    print("\n🗂️  预设时代:")
    print("-" * 40)
    for name, era in ERA_PRESETS.items():
        print(f"  {name:25s} | {era.label:20s} | energy={era.base_energy} "
              f"| stability={era.concept_stability}")

    print(f"\n 共 {len(ERA_PRESETS)} 个预设时代")

    print("\n⏰ 自动切换 (年份→最近预设):")
    print("-" * 40)
    test_years = [1750, 1850, 1950, 750, 1200]
    for y in test_years:
        era = hca.historical_axis.switch_to_year(y)
        print(f"  {y} → {hca.historical_axis.current_era} ({era.label})")

    print("\n🎯 按时代名称切换:")
    print("-" * 40)
    hca.switch_to_era("enlightenment_18c")
    print(f"  当前: {hca.historical_axis.current_year}年 "
          f"({hca.historical_axis.current_era})")

    print("\n🧠 思维模拟:")
    print("-" * 40)
    r = hca.simulate_thought("如何从伦敦前往巴黎？", year=1750)
    print(f"  年份: {r['year']} | 时代: {r['era']}")
    print(f"  能量: {r['base_energy']} | 衰减: {r['attention_decay']}")
    print(f"  语言: {r['language_style']} | 权威: {r['knowledge_authority']}")

    print("\n🔄 跨时代比较:")
    print("-" * 40)
    results = hca.compare_eras(
        "最快的旅行方式是什么？",
        ["enlightenment_18c", "industrial_19c", "modern_20c"])
    for r in results:
        print(f"  {r['year']}年 ({r['era']}): "
              f"energy={r['base_energy']} style={r['language_style']}")

    print("\n📚 历史文本学习:")
    print("-" * 40)
    lr = hca.learn_from_historical_text(
        "马车的轮子由木头制成，需要定期上油润滑。驿站间距约30里。",
        year=1750, source="travel_log")
    print(f"  年份{lr['year']} | 来源{lr['source']}")

    print(f"\n📊 统计: {hca.get_stats()}")

    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_historical()
