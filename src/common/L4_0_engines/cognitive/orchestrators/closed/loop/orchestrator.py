r"""
闭环编排器 — 统一调度四环

    认知意识 → 推理 → 训练 → 学习 → 认知意识

每个周期:
  1. 读取意识信号 (ConsciousnessLoop / EmergenceMiddleware)
  2. 推理执行 (UnifiedCognitiveLoop / AutoEvolutionPipeline)
  3. 训练更新 (DistillationComponent / LearnTrainer)
  4. 学习反馈 (RSIOrchestrator → consciousness.update)
  5. 回写意识 (闭环)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import logging, time, threading, os, numpy as np
from typing import Any, Dict, List, Optional
from collections import deque

_logger = get_logger("closed_loop")


class ReasoningTraceCollector(BaseModule):
    """推理追踪收集器 — 将推理过程的中间状态转为训练样本

    收集:
      - UnifiedCognitiveLoop 的 CHECK 差异向量 (drift_score, align_score)
      - CORRECT 修正动作 (action_type, params, delta)
      - AutoEvolutionPipeline 的进化候选 (best_architecture)
      - reflection 反思文本 (text + cognitive_signal)
    """

    def __init__(self, max_traces: int = 200):
        self.max_traces = max_traces
        self._traces: deque = deque(maxlen=max_traces)
        self._embeddings: deque = deque(maxlen=max_traces)
        self._topic_map: Dict[str, int] = {}

    def push_cognitive_cycle(self, verdict, drift_score: float,
                             action: dict, correction: dict) -> None:
        """从 UnifiedCognitiveLoop 收集 CHECK/CORRECT 结果"""
        trace = {
            "type": "cognitive_cycle",
            "drift_score": drift_score,
            "verdict_level": getattr(verdict, "level", None),
            "action_type": action.get("action_type", "unknown"),
            "correction_delta": correction.get("delta", 0.0),
            "timestamp": time.time(),
        }
        self._traces.append(trace)

        if "embedding" in action:
            self._embeddings.append(np.array(action["embedding"], dtype=np.float32))

    def push_evolution_candidate(self, architecture: dict,
                                 fitness: float, generation: int) -> None:
        """从 AutoEvolutionPipeline 收集进化候选"""
        trace = {
            "type": "evolution_candidate",
            "fitness": fitness,
            "generation": generation,
            "architecture_keys": list(architecture.keys())[:20],
            "timestamp": time.time(),
        }
        self._traces.append(trace)

        arch_bytes = str(sorted(architecture.keys())).encode("utf-8")
        np.random.seed(abs(hash(arch_bytes)) % (2**31 - 1))
        emb = np.random.randn(128).astype(np.float32)
        emb /= np.linalg.norm(emb) + 1e-8
        self._embeddings.append(emb)

    def push_reflection(self, text: str, signal: dict,
                        topic: str = "reflection") -> None:
        """从反思引擎收集反思文本"""
        trace = {
            "type": "reflection",
            "text": text[:200],
            "energy": signal.get("energy", 0.5),
            "entropy": signal.get("entropy", 0.3),
            "topic": topic,
            "timestamp": time.time(),
        }
        self._traces.append(trace)

        self._topic_map[topic] = self._topic_map.get(topic, 0) + 1

        text_bytes = text.encode("utf-8")
        np.random.seed(abs(hash(text_bytes)) % (2**31 - 1))
        emb = np.random.randn(128).astype(np.float32)
        emb /= np.linalg.norm(emb) + 1e-8
        self._embeddings.append(emb)

    def get_training_embeddings(self, max_count: int = 32) -> List[np.ndarray]:
        """导出累积嵌入作为训练样本"""
        if len(self._embeddings) == 0:
            return []
        embs = list(self._embeddings)
        if len(embs) > max_count:
            step = len(embs) // max_count
            embs = embs[::step][:max_count]
        return embs

    def get_traces_since(self, last_idx: int = 0) -> list:
        all_traces = list(self._traces)
        return all_traces[last_idx:]

    def get_stats(self) -> dict:
        return {
            "total_traces": len(self._traces),
            "total_embeddings": len(self._embeddings),
            "by_type": {
                "cognitive": sum(1 for t in self._traces if t["type"] == "cognitive_cycle"),
                "evolution": sum(1 for t in self._traces if t["type"] == "evolution_candidate"),
                "reflection": sum(1 for t in self._traces if t["type"] == "reflection"),
            },
            "topics": dict(sorted(self._topic_map.items(),
                                  key=lambda x: x[1], reverse=True)[:10]),
        }

    def clear(self):
        self._traces.clear()
        self._embeddings.clear()
        self._topic_map.clear()


class ClosedLoopOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ClosedLoopOrchestrator(L4)是统一闭环编排器，按consciousness→reasoning→training→learning顺序调度四环。与L3_0_base中的ClosedLoopOrchestrator功能重叠，建议以L4版本为权威实现。)

    统一闭环编排器

    按顺序调度四环:
      consciousness → reasoning → training → learning → (回写意识)

    用法:
        orch = ClosedLoopOrchestrator(system=tiandao_system)
        orch.start(interval_s=5.0)
    """

    def __init__(self, system: Any = None):
        self._system = system
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cycle_count = 0
        self._interval_s = 5.0
        self._trace_collector = ReasoningTraceCollector(max_traces=200)
        self._stats: Dict[str, float] = {}
        self._history: deque = deque(maxlen=100)

        # ── [B4 闭环] 事件驱动 + 兜底节流 ──
        self._last_cycle_end = 0.0   # 最近一次周期结束时间戳（防事件唤醒忙循环）
        self._min_event_interval = 0.5  # 事件唤醒最小间隔（ss）

        # ── MetaPact 内化: 心跳引擎 + 用户画像 ──
        self._heartbeat: Any = None
        self._user_profile: Any = None
        self._heartbeat_msg_queue: deque = deque(maxlen=10)
        try:
            from common.L4_0_engines.infra.heartbeat.engine import HeartbeatEngine
            from common.L4_0_engines.cognitive.profile.user.profile.manager import UserProfileManager
            self._heartbeat = HeartbeatEngine()
            self._user_profile = UserProfileManager()
            _logger.info("[闭环] 心跳引擎+用户画像就绪 — MetaPact HEARTBEAT/USER/MEMORY 内化")
        except Exception as e:
            _logger.debug("[闭环] 心跳引擎跳过: %s", e)

    # ── Phase 0: 认知意识读取 ──

    def _phase_consciousness(self) -> Dict[str, float]:
        """读取意识矩阵当前状态"""
        cog = {"energy": 0.5, "entropy": 0.3, "attention": 0.5, "coherence": 0.5}

        try:
            orch = self._system  # learn_orchestrator
            if orch is None:
                return cog

            if hasattr(orch, "_emergence_middleware") and orch._emergence_middleware is not None:
                mw = orch._emergence_middleware
                if mw.is_enabled():
                    emg_status = mw.loop_step()
                    cog.update(emg_status)

            if hasattr(orch, "_consciousness") and orch._consciousness is not None:
                cs = orch._consciousness
                if hasattr(cs, "consciousness_energy"):
                    cog["energy"] = float(cs.consciousness_energy)
                if hasattr(cs, "_hilbert_coherence"):
                    cog["coherence"] = float(cs._hilbert_coherence)
                if hasattr(cs, "_hilbert_entropy"):
                    cog["entropy"] = float(cs._hilbert_entropy)
                if hasattr(cs, "_hilbert_purity"):
                    cog["purity"] = float(cs._hilbert_purity)

                # 冷启动暖机: 如果意识值过低 (< 0.3), 注入默认感官激活
                if cog["energy"] < 0.3 or cog["coherence"] < 0.3:
                    import numpy as np
                    warm_feat = np.full(256, 0.5, dtype=np.float32)
                    warm_feat[:10] = np.array([0.6, 0.3, 0.5, 0.4, 0.55,
                                               0.45, 0.65, 0.35, 0.5, 0.6],
                                              dtype=np.float32)
                    try:
                        cs.update(warm_feat, residual=True, residual_weight=0.15)
                        cog["energy"] = float(getattr(cs, "consciousness_energy", 0.5))
                        cog["coherence"] = float(getattr(cs, "_hilbert_coherence", 0.5))
                        cog["entropy"] = float(getattr(cs, "_hilbert_entropy", 0.3))
                    except Exception as e:
                        _logger.warning("_phase_consciousness 执行失败: %s", e)
        except Exception as e:
            _logger.warning("_phase_consciousness 执行失败: %s", e)

        return cog

    # ── [B3 闭环] 真实感知语义嵌入（替换推理的纯随机嵌入） ──

    def _reasoning_embedding(self, cog: dict, dim: int = 128) -> np.ndarray:
        """[B3 闭环] 生成推理动作的语义嵌入。

        优先取真实感知语义（RealtimeTrainingData.perception_semantic —— 从感知帧
        vision/audio/touch 投影融合，非随机）；感知源不可用/无真实帧时确定性回退
        （由意识标量构造，相同状态→相同嵌入）。

        修复"闭环推理用 np.random.randn(128) 纯随机嵌入污染训练样本"的断点。
        L8：任何异常 → 确定性语义回退，绝不 crash。
        """
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import (
                RealtimeTrainingData)
            rtd = RealtimeTrainingData.get_instance()
            if rtd is not None and getattr(rtd, "ok", False):
                sem = rtd.perception_semantic(dim=dim)
                if sem is not None:
                    return sem
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_reasoning_embedding 执行失败: %s", e)
        return self._semantic_from_cog(cog, dim=dim)

    def _semantic_from_cog(self, cog: dict, dim: int = 128) -> np.ndarray:
        """确定性语义回退：由意识标量构造（相同状态→相同嵌入），非纯随机。"""
        energy = max(0.0, float(cog.get("energy", 0.5)))
        entropy = max(0.0, float(cog.get("entropy", 0.3)))
        coherence = max(0.0, float(cog.get("coherence", 0.5)))
        emb = np.zeros(dim, dtype=np.float32)
        emb[0] = energy
        emb[1] = entropy
        emb[2] = coherence
        # 确定性种子：量化意识标量组合（相同状态→相同嵌入，避免 hash 进程漂移）
        seed = int(energy * 1e4) % (2**31 - 1)
        seed = (seed * 31 + int(entropy * 1e4)) % (2**31 - 1)
        seed = (seed * 31 + int(coherence * 1e4)) % (2**31 - 1)
        rng = np.random.RandomState(seed)
        if dim > 3:
            # 小幅确定性噪声：填充高维语义空间却不过度稀释意识标量（避免
            # 125 维 std=1 随机把 [0:3] 意识通道稀释到 ~0.05 而使嵌入几乎不反映意识）
            emb[3:] = rng.randn(dim - 3).astype(np.float32) * 0.1
        norm = np.linalg.norm(emb) + 1e-8
        return (emb / norm).astype(np.float32)

    def _perception_sensory(self, cog: dict, dim: int = 256,
                            improve: float = 0.0) -> np.ndarray:
        """[B3 闭环] 训练/学习用感知特征向量（256D）。

        [0:3] 放 改进量/能量/一致性 标量；[3:] 填充真实感知语义（感知帧投影，
        128D 平铺到 253 维），使梯度下降与意识更新真正吃到多模态信号，而非
        仅 3 个标量 + 全零的"空转"感官。
        """
        sem = self._reasoning_embedding(cog, dim=128)
        out = np.zeros(dim, dtype=np.float32)
        out[0] = max(0.0, float(improve))
        out[1] = float(cog.get("energy", 0.5))
        out[2] = float(cog.get("coherence", 0.5))
        tail = dim - 3
        rep = sem
        guard = 0
        while rep.size < tail and guard < 8:
            rep = np.concatenate([rep, sem])
            guard += 1
        out[3:] = rep[:tail]
        return out

    # ── Phase 1: 推理 ──

    def _phase_reasoning(self, cog: dict) -> dict:
        """执行推理，收集轨迹"""
        result = {"cycles": 0, "traces": []}

        try:
            orch = self._system  # learn_orchestrator
            if orch is None:
                return result

            cognitive_loop = getattr(orch, "_cognitive_loop", None)
            if cognitive_loop and hasattr(cognitive_loop, "execute_cycle"):
                test_action = {
                    "action_type": "observe",
                    "params": {"energy": cog["energy"],
                               "entropy": cog["entropy"]},
                    # [B3 闭环] 感知语义嵌入：真实感知帧投影（无帧→确定性回退），
                    # 避免 np.random.randn 纯随机污染训练样本
                    "embedding": self._reasoning_embedding(cog),
                }
                loop_out = cognitive_loop.execute_cycle(
                    test_action, goal="closed_loop_inference")
                if loop_out:
                    verdict = loop_out.get("verdict", {})
                    drift = loop_out.get("drift", 0.0)
                    correction = loop_out.get("correction", {})
                    self._trace_collector.push_cognitive_cycle(
                        verdict, float(drift), test_action, correction)
                    result["cycles"] = 1

            return result
        except Exception as e:
            _logger.debug("reasoning phase skip: %s", e)
            return result

    # ── Phase 2: 训练 ──

    def _phase_training(self, cog: dict) -> dict:
        """执行训练更新"""
        result = {"trained": False, "loss": 0.0}

        try:
            orch = self._system  # learn_orchestrator
            if orch is None:
                return result

            # [B3 闭环] 感知特征向量：含真实感知语义（感知帧投影）而非仅 3 标量+全零
            sensory = self._perception_sensory(cog)

            if hasattr(orch, "_trainer") and orch._trainer is not None:
                trainer = orch._trainer
                if hasattr(trainer, "train_step"):
                    train_result = trainer.train_step(sensory)
                    result["trained"] = True
                    result["loss"] = float(train_result.get("loss", 0.0))

            if hasattr(orch, "_unified_training") and orch._unified_training is not None:
                ut = orch._unified_training
                if hasattr(ut, "unified_train_step"):
                    ut.unified_train_step(sensory)

            return result
        except Exception as e:
            _logger.debug("training phase skip: %s", e)
            return result

    # ── Phase 3: 学习反馈 ──

    def _phase_learning(self, cog: dict, train_result: dict) -> dict:
        """执行学习反馈 — RSI 改进 + 写回意识"""
        result = {"rsi_triggered": False, "improvement": 0.0}

        try:
            orch = self._system  # learn_orchestrator
            if orch is None:
                return result

            rsi = getattr(orch, "_rsi_orchestrator", None)
            if rsi is None:
                try:
                    from common.L4_0_engines.cognitive.orchestrators.rsi_orchestrator import RSIOrchestrator
                    rsi = RSIOrchestrator()
                    orch._rsi_orchestrator = rsi
                except Exception as e:
                    _logger.warning("_phase_learning 执行失败: %s", e)

            if rsi is not None and self._cycle_count % 3 == 0:
                try:
                    rsi_results = rsi.run_consciousness_cycle(
                        system=orch, max_iterations=1)
                    if rsi_results:
                        result["rsi_triggered"] = True
                        result["improvement"] = float(
                            rsi_results[0].improvement if hasattr(
                                rsi_results[0], "improvement") else 0.0)
                except Exception as e:
                    _logger.warning("_phase_learning 执行失败: %s", e)

            if hasattr(orch, "_consciousness") and orch._consciousness is not None:
                cs = orch._consciousness
                improve = max(0.0, train_result.get("loss", 0.0))
                # [B3 闭环] 写回意识的特征向量含真实感知语义（感知帧投影），
                # 而非仅 3 标量+全零——意识标量接真实帧
                feature = self._perception_sensory(cog, improve=improve)
                feature[2] = result.get("improvement", 0.0)
                try:
                    cs.update(feature, residual=True, residual_weight=0.05)
                except Exception as e:
                    _logger.warning("_phase_learning 执行失败: %s", e)

            return result
        except Exception as e:
            _logger.debug("learning phase skip: %s", e)
            return result

    # ── Phase 4: 心跳 (MetaPact HEARTBEAT) ──

    def _phase_heartbeat(self, cog: dict) -> dict:
        """心跳检测 — 五阶段状态机 + 用户画像注入"""
        result = {"stage": 1, "affinity": 0, "triggered": False, "message": None,
                  "mood": 50, "miss": 0, "energy": 100}

        try:
            if self._heartbeat is not None:
                hb_result = self._heartbeat.pulse(cog)
                result.update(hb_result)

                # 如果触发主动消息，加入队列
                if hb_result.get("triggered") and hb_result.get("message"):
                    self._heartbeat_msg_queue.append({
                        "time": time.time(),
                        "message": hb_result["message"],
                        "stage": hb_result.get("stage", 1),
                    })
                    _logger.info("[心跳] 触发主动消息: stage=%d '%s'",
                                hb_result["stage"], hb_result["message"][:40])
                    # 触发时反馈: 用 trace 记录心跳事件供训练使用
                    self._trace_collector.push_reflection(
                        f"[heartbeat_stage{hb_result['stage']}] {hb_result['message'][:60]}",
                        {"heartbeat_triggered": True, "stage": hb_result["stage"]},
                        "heartbeat")

            if self._user_profile is not None:
                up_signal = self._user_profile.to_consciousness_signal()
                cog.update(up_signal)

            return result
        except Exception as e:
            _logger.debug("heartbeat phase skip: %s", e)
            return result

    # ── [B4 闭环] 事件驱动信号源 ──

    def _rtd(self) -> Any:
        """获取 RealtimeTrainingData 单例（事件驱动信号源）。不可用/未启用 → None。"""
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import (
                RealtimeTrainingData)
            rtd = RealtimeTrainingData.get_instance()
            if rtd is not None and getattr(rtd, "ok", False):
                return rtd
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_rtd 执行失败: %s", e)
        return None

    def _wait_next_cycle(self, timeout: float) -> None:
        """[B4 闭环] 事件驱动 + 兜底节流等待。

        不再纯 5s 定时轮询：等待 RealtimeTrainingData 发生新事件
        （输出反馈入队 / 外部感官注入 → wake_version 自增）立即唤醒执行周期，
        实现"输出→反馈→触发学习"的实时闭环；无事件时按 interval 兜底保活；
        stop 立即退出。事件唤醒受 _min_event_interval 约束防忙循环。
        """
        rtd = self._rtd()
        if rtd is None:
            self._stop.wait(timeout)
            return
        base_ver = rtd.wake_version()
        deadline = time.time() + timeout
        while not self._stop.is_set():
            if rtd.wake_version() != base_ver:
                # 新事件：若距上次周期足够（防忙循环）则立即进入下一周期
                if time.time() - self._last_cycle_end >= self._min_event_interval:
                    return
            remaining = deadline - time.time()
            if remaining <= 0:
                return  # 兜底节流到期
            # 分片等待：兼顾 stop 响应与新事件到来（每 0.25s 探测一次）
            self._stop.wait(min(0.25, remaining))

    # ── 主循环 ──

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._cycle_count += 1
                t0 = time.time()

                # Phase 0: 意识
                cog = self._phase_consciousness()

                # Phase 1: 推理
                reasoning = self._phase_reasoning(cog)

                # Phase 2: 训练
                training = self._phase_training(cog)

                # Phase 3: 学习反馈 (闭环)
                learning = self._phase_learning(cog, training)

                # Phase 4: 心跳检测 (MetaPact HEARTBEAT 内化)
                heartbeat = self._phase_heartbeat(cog)

                elapsed = time.time() - t0
                self._stats = {
                    "cycle": self._cycle_count,
                    "energy": round(cog["energy"], 4),
                    "coherence": round(cog.get("coherence", 0.5), 4),
                    "reasoning_cycles": reasoning.get("cycles", 0),
                    "train_loss": round(training.get("loss", 0.0), 5),
                    "rsi_improvement": round(learning.get("improvement", 0.0), 4),
                    "heartbeat_stage": heartbeat.get("stage", 0),
                    "elapsed_s": round(elapsed, 2),
                }

                trace_count = self._trace_collector.get_stats()["total_traces"]
                if self._cycle_count % 5 == 0:
                    hb = heartbeat
                    _logger.info("[闭环] #%d: E=%.3f C=%.3f T=%.4f R=%d tr=%d ♥s%d a%.0f",
                                self._cycle_count, cog["energy"], cog.get("coherence", 0.5),
                                training.get("loss", 0.0), reasoning.get("cycles", 0),
                                trace_count, hb.get("stage", 0), hb.get("affinity", 0))

                self._history.append(dict(self._stats))
            except Exception as e:
                _logger.debug("[闭环] 周期跳过: %s", e)

            self._last_cycle_end = time.time()
            sleep_time = max(0.1, self._interval_s - (time.time() - t0))
            self._wait_next_cycle(sleep_time)

    # ── 公开接口 ──

    def start(self, interval_s: float = 5.0):
        if self._running:
            return
        self._interval_s = interval_s
        self._running = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="closed_loop")
        self._thread.start()
        _logger.info("[闭环] 启动: interval=%.1fs", interval_s)

    def stop(self):
        self._stop.set()
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        _logger.info("[闭环] 停止: %d cycles", self._cycle_count)

    def get_stats(self) -> dict:
        return dict(self._stats)

    def get_history(self) -> list:
        return list(self._history)

    def get_trace_stats(self) -> dict:
        return self._trace_collector.get_stats()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    def get_loop_closure_status(self) -> dict:
        """返回五环闭合状态（含心跳）"""
        traces = self._trace_collector.get_stats()
        hb_status = {}
        if self._heartbeat is not None:
            hb_status = self._heartbeat.get_status()
        up_status = {}
        if self._user_profile is not None:
            up_status = self._user_profile.get_summary()
        return {
            "consciousness": bool(self._stats.get("energy", 0) > 0),
            "reasoning": bool(self._stats.get("reasoning_cycles", 0) >= 0),
            "training": bool(self._stats.get("train_loss", 0) >= 0),
            "learning": True,
            "heartbeat": hb_status,
            "user_profile": {
                "facts": up_status.get("fact_count", 0),
                "memories": up_status.get("memory_count", 0),
                "preferences": len(up_status.get("preferences", {})),
            },
            "closed": bool(traces["total_traces"] > 0 and self._cycle_count > 0),
            "cycles": self._cycle_count,
            "traces_collected": traces["total_traces"],
            "by_trace_type": traces["by_type"],
        }
