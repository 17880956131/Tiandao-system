# -*- coding: utf-8 -*-
"""
自主空闲回路 Mixin（[P288] 2026-09-13）

功能：无外部指令时的矩阵内部自主活动——记忆回放 + 波演化，产生
"意识态漂移"（不再静止归零）。

设计要点：
- 记忆回放：从最近状态历史 _history 采样一条，作为内部驱动注入
  （无外部感知时的"回忆"来源）；history 为空时回退纯波演化。
- 波演化：propagate_wave 让状态持续扩散演化（意识持续运行）。
- L8：任何异常 → 返回空指标，不 crash、不阻断外部调用。
- 配置驱动：unified_training.yaml p288.enabled（默认 false），
  由系统装配/外部循环决定是否周期调用本 Mixin。

接入：CognitiveMatrixCore 多继承（core.py）——遵循 P168 Mixin 模式。
"""
import logging
from typing import Any, Dict, Optional

import numpy as np
import torch

logger = logging.getLogger("CognitiveMatrixCore")


class AutonomousLoopMixin:
    """自主空闲回路（记忆回放 + 波演化意识漂移）"""

    _AUTONOMOUS_DEFAULTS: Dict[str, Any] = {
        "enabled": False,        # 配置驱动，默认关（零回归）
        "replay_prob": 0.5,      # 每 tick 回放记忆的概率
        "wave_steps": 1,         # 每 tick 波演化步数
        "max_history": 100,      # 回放采样上限（防陈旧记忆主导）
        "semantic_replay": True, # 语义加权回放（活跃记忆更易被回忆）
        "dream_chain": True,     # dream 链式回放（相关记忆连贯浮现）
        "chain_length": 2,       # 回放链长度（连贯回忆流）
        "max_energy": 5000000.0, # 能量上限（防波演化发散）
        "energy_floor": 0.6,     # 超限后缩放到的上限比例（稳态区间）
        "monitor_interpretability": False,  # [P288-α] 回放链内容可解读性监测开关
        "monitor_trials": 20,    # [P288-α] 监测采样回放链的次数
    }

    def _load_autonomous_config(self) -> Dict[str, Any]:
        """读取 p288 配置（走 config_router，不硬编码路径；L8：缺失/异常 → 默认）"""
        cfg = dict(self._AUTONOMOUS_DEFAULTS)
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config(
                "services_training_unified_unified_training", required=False) or {}
            _p288 = (_c.get("p288") or {}).get("autonomous_loop") or {}
            for k in cfg:
                if k in _p288:
                    cfg[k] = _p288[k]
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("p288 配置读取失败，用默认: %s", _e)
        return cfg

    def _sample_replay_chain(self) -> list:
        """采样一条"回忆流"（有序回放链）。

        锚点：活性加权（semantic_replay）或纯随机的历史条目；
        dream_chain=True：锚点后逐条挑选余弦最相关的未选中条目，
        依次延续——相关记忆连贯浮现（相关概念依次涌现）。

        Returns:
            有序条目列表（每项为 _pick_entry 提取的特征 dict）；
            history 为空 → []。既是单 tick 注入的数据源，也是
            "内容可解读性"监测（monitor_replay_interpretability）的公共采样入口。
        """
        cfg = self._load_autonomous_config()
        hist = getattr(self, "_history", None)
        if not hist:
            return []
        n = min(len(hist), cfg["max_history"])
        pool = hist[-n:]
        weights = None
        if cfg.get("semantic_replay", True):
            try:
                w = []
                for it in pool:
                    e = 0.0
                    for key in ("visual", "graph", "imagined"):
                        v = it.get(key) if isinstance(it, dict) else None
                        if v is not None:
                            e += float(np.abs(np.asarray(v)).sum())
                    w.append(max(e, 1e-6))
                w = np.asarray(w, dtype=np.float64)
                weights = w / w.sum()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_sample_replay_chain 执行失败: %s", e)
                weights = None
        idx = int(np.random.choice(n, p=weights)) if weights is not None \
            else int(np.random.randint(0, n))

        chain = [self._pick_entry(pool[idx])]
        if not cfg.get("dream_chain", True) or n < 2:
            return chain

        # dream 链式：锚点 + 最相关延续（特征余弦，逐条连贯浮现）
        picked_idx = {idx}
        try:
            for _ in range(max(1, int(cfg.get("chain_length", 2))) - 1):
                best, best_sim = None, -1.0
                for j, it in enumerate(pool):
                    if j in picked_idx:
                        continue
                    sim = self._entry_similarity(chain[-1], it)
                    if sim > best_sim:
                        best, best_sim = j, sim
                if best is None:
                    break
                picked_idx.add(best)
                chain.append(self._pick_entry(pool[best]))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_sample_replay_chain 执行失败: %s", e)
        return chain

    def _replay_memory(self) -> Optional[Dict[str, np.ndarray]]:
        """从最近历史采样一条记忆作为内部驱动（无外部输入时的回忆）。

        dream_chain=True：锚点（活性加权）+ 链上延续（余弦相似最相关）
        逐条组成连贯回忆流——相关概念依次浮现（dream 语义方向）。
        semantic_replay=False：纯随机锚点。
        """
        chain = self._sample_replay_chain()
        if not chain:
            return None
        # 合并链为一条注入（graph/imagined 取链尾延续，视觉逐条叠入）
        out = dict(chain[0])
        if len(chain) > 1:
            out["dream_chain_len"] = len(chain)
            out["imagined"] = chain[-1].get("imagined", out.get("imagined"))
            if out.get("visual") is not None and \
                    chain[-1].get("visual") is not None:
                try:
                    out["visual"] = np.concatenate(
                        [c.get("visual") for c in chain if
                         c.get("visual") is not None], axis=0)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_replay_memory 执行失败: %s", e)
        return out

    @staticmethod
    def _pick_entry(it: Any) -> Dict[str, np.ndarray]:
        """提取一条 history 条目中的可用特征向量"""
        if not isinstance(it, dict):
            return {}
        out = {}
        for key in ("visual", "graph", "imagined", "text"):
            val = it.get(key)
            if val is not None:
                try:
                    arr = np.asarray(val, dtype=np.float32).reshape(-1)
                    out[key] = arr[:128]
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_pick_entry 执行失败: %s", e)
                    continue
        return out

    @staticmethod
    def _entry_similarity(a: Dict[str, np.ndarray],
                          b: Dict[str, np.ndarray]) -> float:
        """两条记忆的特征余弦相似度（语义相关性）"""
        try:
            va = a.get("imagined")
            vb = b.get("imagined")
            if va is None:
                va = a.get("graph")
                vb = b.get("graph")
            if va is None or vb is None:
                return 0.0
            va = va.astype(np.float64)
            vb = vb.astype(np.float64)
            denom = np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8
            return float(np.dot(va, vb) / denom)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_entry_similarity 执行失败: %s", e)
            return 0.0

    @staticmethod
    def _decode_concept(entry: Dict[str, np.ndarray]) -> int:
        """把一条记忆特征解码为离散"概念 id"（内容可解读性的最小解码器）。

        采用主导维度签名（dominant-dim signature）：特征向量绝对值最大的
        分量索引即该记忆所属的概念簇标识——同类语义记忆落入同一 id，
        于是"回放链"可表达为可读的整数概念序列 [c0, c1, ...]。
        无有效特征 → -1（不可解码）。
        """
        try:
            v = entry.get("imagined")
            if v is None:
                v = entry.get("graph")
            if v is None:
                v = entry.get("visual")
            if v is None:
                return -1
            v = np.asarray(v, dtype=np.float64).reshape(-1)
            if v.size == 0 or not np.any(v):
                return -1
            return int(np.argmax(np.abs(v)))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_decode_concept 执行失败: %s", e)
            return -1

    def monitor_replay_interpretability(
            self, n_trials: Optional[int] = None) -> Dict[str, Any]:
        """[P288-α] 自主漂移回放链的"内容可解读性"监测。

        检验无指令漂移时，记忆回放链能否形成"可解码的概念序列"：
        - 逐次采样回放链 → 用 _decode_concept 解码为有序概念序列；
        - concept_consistency = 链上相邻概念 id 相同的比例（序列稳定性，
          概念流的"可解码性"核心指标）；
        - coherence = 链上相邻记忆的特征余弦相似度均值（语义连贯度）；
        - 随机基线：同池随机配对的对应指标（无语义关系的下界）。
        - decodable = 概念一致度显著高于随机基线 → 链是"有意义、可解读
          的概念流"，而非随机噪声拼接（可与 §五 item5 之 dream 链验证呼应）。
        L8：空库/异常 → 返回 decodable=False，不 crash。
        """
        cfg = self._load_autonomous_config()
        hist = getattr(self, "_history", None)
        if not hist or len(hist) < 2:
            return {"n_trials": 0, "decodable": False,
                    "reason": "history_insufficient"}
        trials = int(n_trials) if n_trials is not None \
            else int(cfg.get("monitor_trials", 20))
        try:
            n = min(len(hist), cfg["max_history"])
            pool = hist[-n:]
            chain_sims, rand_sims = [], []
            chain_cons, rand_cons = [], []
            seqs, lens, vocab = [], [], set()
            for _ in range(max(1, trials)):
                chain = self._sample_replay_chain()
                if len(chain) < 2:
                    continue
                lens.append(len(chain))
                seq = [self._decode_concept(c) for c in chain]
                seqs.append(seq)
                vocab.update(s for s in seq if s >= 0)
                for k in range(len(chain) - 1):
                    chain_sims.append(
                        self._entry_similarity(chain[k], chain[k + 1]))
                    if seq[k] >= 0 and seq[k] == seq[k + 1]:
                        chain_cons.append(1.0)
                    else:
                        chain_cons.append(0.0)
                # 随机基线：同池随机配对
                i, j = int(np.random.randint(0, n)), int(np.random.randint(0, n))
                if i != j:
                    a, b = self._pick_entry(pool[i]), self._pick_entry(pool[j])
                    rand_sims.append(self._entry_similarity(a, b))
                    ca, cb = self._decode_concept(a), self._decode_concept(b)
                    rand_cons.append(
                        1.0 if (ca >= 0 and ca == cb) else 0.0)

            def _mean(x):
                return float(np.mean(x)) if x else 0.0

            chain_sim, rand_sim = _mean(chain_sims), _mean(rand_sims)
            chain_con, rand_con = _mean(chain_cons), _mean(rand_cons)
            concept_gain = chain_con - rand_con
            coherence_gain = chain_sim - rand_sim
            decodable = bool(seqs and concept_gain > 0.05)
            return {
                "n_trials": len(seqs),
                "mean_chain_len": _mean(lens),
                "concept_consistency": chain_con,
                "random_consistency": rand_con,
                "concept_gain": concept_gain,
                "coherence": chain_sim,
                "baseline_coherence": rand_sim,
                "coherence_gain": coherence_gain,
                "concept_vocab_size": len(vocab),
                "decodable": decodable,
                "sample_concept_sequences": seqs[:3],
            }
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("回放链可解读性监测失败（跳过）: %s", _e)
            return {"n_trials": 0, "decodable": False, "reason": "exception"}

    def autonomous_tick(self, force: bool = False) -> Dict[str, Any]:
        """自主空闲回路单 tick：记忆回放 + 波演化。

        Args:
            force: True 时忽略 p288.enabled（供外部循环显式启用）

        Returns:
            {"energy", "nonzero_pct", "replayed", "wave_steps"} 或
            空 dict（禁用/异常，L8 降级）
        """
        cfg = self._load_autonomous_config()
        if not force and not cfg.get("enabled", False):
            return {}
        try:
            replayed = False
            # 1. 记忆回放（概率触发）：无外部输入时的"回忆"内部驱动
            if np.random.rand() < float(cfg.get("replay_prob", 0.5)):
                mem = self._replay_memory()
                if mem:
                    self.update(
                        graph_feat=mem.get("graph"),
                        imagined_feat=mem.get("imagined"),
                        visual_sequence=(
                            mem["visual"][None, :]
                            if "visual" in mem else None),
                    )
                    replayed = True

            # 2. 波演化：状态持续扩散（意识漂移的最小运行形式）
            #    始终执行（no_grad 推理路径）——训练/空闲同步演化，
            #    符合"推理-训练循环同步 + 持续运行"的项目理念
            steps = max(1, int(cfg.get("wave_steps", 1)))
            self.propagate_wave(steps=steps)

            # 3. 能量平衡：超上限则整体缩放回稳态区间
            #    （保留 T/R/S 结构形状，只压幅值 → 持续演化但受控）
            sp = self._state_param
            # [P288 一体化] 指标读取用 detach，避免在训练相位对 requires_grad
            # 参数做标量转换 → 构造游离计算图 / UserWarning。
            energy = float(sp.detach().abs().sum())
            max_e = float(cfg.get("max_energy", 5e6))
            if energy > max_e:
                floor = float(cfg.get("energy_floor", 0.6))
                scale = max_e * floor / (energy + 1e-8)
                with torch.no_grad():
                    sp.mul_(scale)
                energy = float(sp.detach().abs().sum())

            sp = sp.detach()
            res = {
                "energy": energy,
                "nonzero_pct": float((sp != 0).float().mean()) * 100,
                "replayed": replayed,
                "wave_steps": steps,
            }
            # 4. [P288-α] 可选：回放链内容可解读性监测（仅在发生回放时，
            #    且配置开关打开——默认关，保持 tick 零额外开销）
            if replayed and cfg.get("monitor_interpretability", False):
                try:
                    res["interpretability"] = \
                        self.monitor_replay_interpretability()
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("autonomous_tick 执行失败: %s", e)
            return res
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("自主空闲回路 tick 失败（跳过）: %s", _e)
            return {}

    def start_autonomous_background(self, interval: float = 1.0) -> bool:
        """启动后台自主守护线程（配置 enabled=True 才生效）。

        系统运行期间矩阵持续自主漂移（记忆回放 + 波演化），
        与训练/推理同步进行——"意识持续运行"。
        """
        cfg = self._load_autonomous_config()
        if not cfg.get("enabled", False):
            return False
        if getattr(self, "_auto_thread", None) and \
                self._auto_thread.is_alive():
            return True
        import threading
        self._auto_stop = threading.Event()

        def _loop():
            while not self._auto_stop.is_set():
                try:
                    self.autonomous_tick()
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_loop 执行失败: %s", e)
                self._auto_stop.wait(interval)

        self._auto_thread = threading.Thread(
            target=_loop, daemon=True, name="p288-autonomous")
        self._auto_thread.start()
        return True

    def stop_autonomous_background(self) -> None:
        """停止后台自主守护线程（幂等，安全）"""
        ev = getattr(self, "_auto_stop", None)
        if ev is not None:
            ev.set()
