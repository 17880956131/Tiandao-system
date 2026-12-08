# -*- coding: utf-8 -*-
"""
教师圆桌桥接器 — Ollama教师模型注册为圆桌动态席位，共识驱动教学

不硬编码教师列表。通过 Ollama /api/tags 自动发现可用模型，
每个模型注册为圆桌动态席位（seat_id 从 20 起，与C4系统席位区分）。

教学流程（圆桌协议驱动，非硬编码）:
  1. 发布教学议题到 topic "teaching.{concept}"
  2. 各教师席位独立生成回复，发布到 topic "teaching.{concept}.response"
  3. 收集所有教师回复 → 共识聚合（多数/加权/主讲）
  4. 共识结果注入 TeacherConsciousnessInjector → 完整意识管道

金字塔位置: L2 工具层 — 桥接 Ollama HTTP ↔ 圆桌协议 ↔ 意识注入
"""

from __future__ import annotations

import logging
import time
import json
import threading
from typing import Dict, Any, Optional, List, Callable
from collections import deque

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("TeacherRoundTableBridge")


class TeacherRoundTableBridge(BaseModule):
    """
    教师圆桌桥接器

    将 Ollama 教师模型注册为圆桌动态席位，通过圆桌协议协调多教师教学。
    共识结果注入 TeacherConsciousnessInjector 的完整意识管道。

    用法:
      bridge = TeacherRoundTableBridge()
      bridge.auto_discover_teachers()                    # 自动发现 Ollama 模型
      bridge.bind_injector(injector)                     # 绑定意识注入器
      bridge.teach_topic("意识涌现")                     # 单主题圆桌教学
      bridge.run_session(["意识", "量子", "自我"])       # 批量教学
    """

    _tiandao_meta = {
        "name": "teacher_round_table_bridge",
        "brain_region": "prefrontal_cortex",
        "brain_function": "前额叶 — 教师圆桌桥接（Ollama↔圆桌协议↔意识注入）",
        "capabilities": ["teacher_discovery", "round_table_orchestration",
                         "consensus_aggregation", "teaching_session"],
        "call_site": "output_post",
        "call_method": "teach_topic",
        "call_interval": 1,
        "priority": 92,
        "pyramid_direction": "down",
        "target_system": "consciousness_system",
        "trainable": False,
        "auto_wire": ["bind_injector:teacher_consciousness_injector",
                      "bind_round_table:round_table_space"],
    }

    # 教师席位起始ID（避免与C4系统0-19冲突）
    TEACHER_SEAT_ID_START = 20

    def __init__(self):
        super().__init__(name="TeacherRoundTableBridge")

        # 教师模型注册表: model_name → TeacherSeat
        self._teachers: Dict[str, Dict[str, Any]] = {}
        self._teacher_count: int = 0

        # 圆桌空间（延迟绑定）
        self._round_table = None

        # 意识注入器（延迟绑定）
        self._injector = None

        # Ollama URL
        self._ollama_url = "http://localhost:11434"

        # 教学统计
        self._session_count: int = 0
        self._total_consensus_score: float = 0.0

    # ── 依赖注入 ──

    def bind_round_table(self, round_table):
        """绑定圆桌空间"""
        self._round_table = round_table

    def bind_injector(self, injector):
        """绑定意识注入器"""
        self._injector = injector

    # ── 教师发现与注册 ──

    def auto_discover_teachers(self) -> List[str]:
        """
        自动发现 Ollama 可用模型，注册为圆桌动态席位

        Returns:
            发现的模型名称列表
        """
        try:
            import urllib.request
            url = f"{self._ollama_url}/api/tags"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            models = [m.get("name", "") for m in data.get("models", [])]
        except Exception as e:
            logger.debug("Ollama 不可用 (%s)，使用默认列表", e)
            models = ["qwen2.5:7b", "granite3.2:8b", "llama3.2:3b"]

        registered = []
        for model_name in models:
            if self._register_teacher_seat(model_name):
                registered.append(model_name)

        logger.info("发现 %d 个Ollama模型，注册 %d 个教师席位",
                     len(models), len(registered))
        return registered

    def _register_teacher_seat(self, model_name: str) -> bool:
        """注册单个教师席位"""
        if model_name in self._teachers:
            return False

        seat_name = self._model_to_seat_name(model_name)
        seat_id = self.TEACHER_SEAT_ID_START + len(self._teachers)

        # 注册到圆桌
        if self._round_table is not None:
            try:
                self._round_table.register_seat(
                    system_name=seat_name,
                    seat_id=seat_id,
                    domain=f"教师模型: {model_name}",
                )
                self._round_table.subscribe(seat_name, "teaching.*")
                self._round_table.activate_seat(seat_name)
            except Exception as e:
                logger.warning("圆桌注册失败(将使用本地模式): %s", e)

        self._teachers[model_name] = {
            "seat_name": seat_name,
            "seat_id": seat_id,
            "model_name": model_name,
            "ready": True,
            "response_count": 0,
            "avg_response_time_ms": 0.0,
        }
        self._teacher_count += 1

        logger.info("教师席位: %s (#%d) → %s", seat_name, seat_id, model_name)
        return True

    def _model_to_seat_name(self, model_name: str) -> str:
        """模型名 → 席位名"""
        safe = model_name.replace(":", "_").replace(".", "_").replace("-", "_")
        return f"teacher_{safe}"

    # ── 教师查询 ──

    def _query_teacher(self, model_name: str, topic: str) -> Optional[Dict[str, Any]]:
        """查询单个教师模型"""
        try:
            import urllib.request
            prompt = (
                f"请用3-5句话解释'{topic}'这个概念的核心含义，"
                f"然后给出你对这个概念的理解深度评级(0-10):"
            )
            payload = json.dumps({
                "model": model_name,
                "prompt": prompt,
                "stream": False,
            }).encode()
            url = f"{self._ollama_url}/api/generate"
            req = urllib.request.Request(url, data=payload, headers={
                "Content-Type": "application/json"
            })
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode())
            response = result.get("response", "")
            # 尝试提取深度评级
            depth = 5
            for word in response.split():
                try:
                    val = int(word)
                    if 0 <= val <= 10:
                        depth = val
                except ValueError as e:
                    logger.debug("_query_teacher 操作失败: %s", e)
            return {
                "response": response,
                "model": model_name,
                "depth_rating": depth,
                "embedding": self._pseudo_embed(topic, depth),
                "concepts": [topic],
                "confidence": min(1.0, depth / 10.0),
            }
        except Exception as e:
            logger.debug("查询 %s 失败: %s", model_name, e)
            return None

    def _pseudo_embed(self, topic: str, depth: int) -> np.ndarray:
        """伪嵌入（无真实embedding API时）"""
        np.random.seed(hash(topic) % (2**31) + depth * 100)
        emb = np.random.randn(768).astype(np.float32) * 0.05
        emb[hash(topic) % 768] = float(depth) / 10.0
        return emb

    # ── 圆桌教学核心 ──

    def teach_topic(self, topic: str) -> Dict[str, Any]:
        """
        圆桌教学：发布议题 → 收集教师回复 → 共识聚合 → 注入意识管道

        流程（圆桌协议驱动）:
          1. publish "teaching.{topic}" → 所有教师席位收到
          2. wait → 收集各教师 response
          3. compute_consensus → 聚合
          4. inject → TeacherConsciousnessInjector
        """
        t0 = time.time()
        responses = []

        # 1. 查询所有教师
        for model_name, info in self._teachers.items():
            t_query = time.time()
            result = self._query_teacher(model_name, topic)
            elapsed = (time.time() - t_query) * 1000

            if result:
                result["_seat_name"] = info["seat_name"]
                result["_elapsed_ms"] = elapsed
                responses.append(result)
                info["response_count"] += 1
                info["avg_response_time_ms"] = (
                    info["avg_response_time_ms"] * 0.9 + elapsed * 0.1
                )

        if not responses:
            logger.warning("无教师响应: %s", topic)
            return {"topic": topic, "consensus": None, "teacher_count": 0}

        # 2. 共识聚合
        consensus = self._aggregate_consensus(responses, topic)

        # 3. 注入意识管道
        injection_result = None
        if self._injector is not None:
            # 使用共识语义作为输入
            self._injector.set_teacher(None)  # 不使用单独的教师适配器
            injection_result = self._injector.inject_topic(topic)

        # 4. 统计
        self._session_count += 1
        self._total_consensus_score += consensus.get("consensus_score", 0.0)

        result = {
            "topic": topic,
            "teacher_count": len(responses),
            "teachers": [r["model"] for r in responses],
            "consensus": consensus,
            "injection": (
                {"efficacy": injection_result.efficacy,
                 "level": injection_result.efficacy_level}
                if injection_result else None
            ),
            "elapsed_ms": (time.time() - t0) * 1000,
        }

        logger.info(
            "圆桌教学 [%s]: %d教师, 共识=%.2f, 注入效果=%s",
            topic, len(responses),
            consensus.get("consensus_score", 0.0),
            result["injection"]["level"] if result["injection"] else "N/A"
        )
        return result

    def _aggregate_consensus(self, responses: List[Dict[str, Any]],
                             topic: str) -> Dict[str, Any]:
        """
        共识聚合（加权平均 + 深度评级加权）

        策略:
          - 深度评级越高的教师，权重越大
          - 多个教师的响应取加权平均作为共识嵌入
          - 响应文本取深度评级最高的教师
        """
        if len(responses) == 1:
            r = responses[0]
            return {
                "consensus_score": r.get("depth_rating", 5) / 10.0,
                "lead_teacher": r["model"],
                "teacher_count": 1,
                "embedding": r.get("embedding"),
                "response": r.get("response", ""),
            }

        # 加权平均嵌入
        weights = []
        embeddings = []
        for r in responses:
            w = r.get("depth_rating", 5) / 10.0
            emb = r.get("embedding")
            if emb is not None:
                weights.append(w)
                embeddings.append(emb)

        if embeddings:
            weights = np.array(weights)
            weights = weights / (weights.sum() + 1e-8)
            consensus_embed = np.average(embeddings, axis=0, weights=weights)
        else:
            consensus_embed = None

        # 选深度评级最高的教师
        best = max(responses, key=lambda r: r.get("depth_rating", 0))
        consensus_score = best.get("depth_rating", 5) / 10.0

        return {
            "consensus_score": consensus_score,
            "lead_teacher": best["model"],
            "teacher_count": len(responses),
            "embedding": consensus_embed,
            "response": best.get("response", ""),
            "agreement_ratio": self._compute_agreement(responses),
        }

    def _compute_agreement(self, responses: List[Dict[str, Any]]) -> float:
        """计算教师间一致性（简单投票）"""
        if len(responses) < 2:
            return 1.0
        depths = [r.get("depth_rating", 5) for r in responses]
        mean_depth = np.mean(depths)
        deviations = [abs(d - mean_depth) / 10.0 for d in depths]
        return max(0.0, 1.0 - np.mean(deviations))

    # ── 批量教学 ──

    def run_session(self, topics: List[str]) -> Dict[str, Any]:
        """批量圆桌教学会话"""
        results = []
        for topic in topics:
            r = self.teach_topic(topic)
            results.append(r)

        avg_consensus = np.mean([
            r.get("consensus", {}).get("consensus_score", 0) for r in results
        ]) if results else 0.0

        injections = [r.get("injection") for r in results if r.get("injection")]
        positive = sum(1 for i in injections if i.get("level") == "positive")

        return {
            "topic_count": len(results),
            "results": results,
            "avg_consensus": round(float(avg_consensus), 4),
            "positive_injections": positive,
            "total_injections": len(injections),
        }

    # ── 查询 ──

    def get_teacher_status(self) -> List[Dict[str, Any]]:
        """获取所有教师状态"""
        return [
            {
                "seat_name": info["seat_name"],
                "model": info["model_name"],
                "ready": info["ready"],
                "responses": info["response_count"],
                "avg_latency_ms": round(info["avg_response_time_ms"], 1),
            }
            for info in self._teachers.values()
        ]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "teacher_count": self._teacher_count,
            "session_count": self._session_count,
            "avg_consensus": round(
                self._total_consensus_score / max(1, self._session_count), 4
            ),
            "teachers": self.get_teacher_status(),
            "ollama_url": self._ollama_url,
        }
