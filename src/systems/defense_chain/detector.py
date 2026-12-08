"""天盾 — 动态安全检测算法

补充 tiandun_shield 的简单关键词匹配和固定窗口限流：
  - AdaptiveRateLimiter: 滑动窗口 + 标准差检测 + 动态窗口
  - BehaviorProfiler: 请求者行为画像 + 余弦相似度异常检测
  - SecurityScorer: 综合安全评分 0-100
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule


class AdaptiveRateLimiter(BaseModule):
    """自适应滑动窗口限流器

    动态窗口 + 标准差检测:
      - 流量低 → 自动扩大窗口（节省内存）
      - 流量高 → 自动缩小窗口（提高精度）
      - mean_rate ± 3σ 触发 DDoS 告警
    """
    _tiandao_meta = {
        "name": "adaptive_rate_limiter",
        "brain_region": "hypothalamus_regulation",
        "brain_function": "下丘脑调节区 — 自适应限流与DDoS检测",
        "role": "monitor",
        "trainable": False,
        "call_method": "check_rate",
        "description": "滑动窗口+标准差检测+动态窗口限流",
    }

    def __init__(
        self,
        name: str = "adaptive_rate_limiter",
        config: Dict[str, Any] = None,
    ):
        super().__init__(name=name, config=config)
        self._windows: Dict[str, deque] = defaultdict(deque)
        self._base_window_s: float = float(
            self.config.get("base_window_s", 60.0))
        self._min_window_s: float = float(
            self.config.get("min_window_s", 5.0))
        self._max_window_s: float = float(
            self.config.get("max_window_s", 300.0))
        self._max_requests: int = int(
            self.config.get("max_requests", 100))
        self._std_multiplier: float = float(
            self.config.get("std_multiplier", 3.0))
        self._history_len: int = int(
            self.config.get("history_len", 30))
        self._rate_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._history_len))
        self._stats_lock: Dict[str, Any] = {}
        self._blocked_count: int = 0
        self._allowed_count: int = 0
        self._ddos_alerts: int = 0

    def _compute_dynamic_window(self, requester_id: str) -> float:
        history = self._rate_history.get(requester_id)
        if history is None or len(history) < 3:
            return self._base_window_s
        avg_rate = sum(history) / len(history)
        if avg_rate < 0.5:
            return min(self._base_window_s * 1.5, self._max_window_s)
        if avg_rate > 10.0:
            return max(self._base_window_s * 0.5, self._min_window_s)
        return self._base_window_s

    def _cleanup_stale(self) -> None:
        now = time.time()
        stale_ids = []
        for rid, win in self._windows.items():
            if not win:
                stale_ids.append(rid)
                continue
            age = now - win[0]
            if age > self._max_window_s * 3:
                stale_ids.append(rid)
        for rid in stale_ids:
            self._windows.pop(rid, None)
            self._rate_history.pop(rid, None)

    def check_rate(self, requester_id: str) -> Tuple[bool, str]:
        now = time.time()
        dynamic_window = self._compute_dynamic_window(requester_id)
        win = self._windows[requester_id]

        while win and now - win[0] > dynamic_window:
            win.popleft()

        win.append(now)
        count = len(win)

        rate_current = count / dynamic_window
        rh = self._rate_history[requester_id]
        rh.append(rate_current)

        if len(rh) >= 5:
            mean_rate = float(np.mean(rh))
            std_rate = float(np.std(rh)) if len(rh) > 1 else 0.001
            upper = mean_rate + self._std_multiplier * std_rate
            if rate_current > upper and mean_rate > 0.01:
                self._ddos_alerts += 1
                self._blocked_count += 1
                return False, (
                    f"ddos_suspected: rate={rate_current:.2f} > "
                    f"upper={upper:.2f} (μ={mean_rate:.2f}, σ={std_rate:.2f})")

        if count > self._max_requests:
            self._blocked_count += 1
            return False, (
                f"rate_limit_exceeded: {count} > {self._max_requests}")

        self._allowed_count += 1
        if len(self._windows) > 5000:
            self._cleanup_stale()
        return True, "allowed"

    def get_stats(self) -> Dict[str, Any]:
        active = sum(1 for w in self._windows.values() if w)
        window_sizes = [
            len(w) for w in self._windows.values() if len(w) >= 5]
        avg_rate = float(np.mean(window_sizes)) if window_sizes else 0.0
        return {
            "active_requesters": active,
            "total_requesters": len(self._windows),
            "blocked": self._blocked_count,
            "allowed": self._allowed_count,
            "ddos_alerts": self._ddos_alerts,
            "avg_window_requests": round(avg_rate, 2),
            "base_window_s": self._base_window_s,
            "std_multiplier": self._std_multiplier,
        }


class BehaviorProfiler(BaseModule):
    """请求者行为画像与异常检测

    每个 requester 维护行为向量:
      (req_freq, avg_payload_len, endpoint_entropy, error_ratio)

    使用余弦相似度检测异常: 新请求向量 vs 历史平均值
    """
    _tiandao_meta = {
        "name": "behavior_profiler",
        "brain_region": "amygdala_profiler",
        "brain_function": "杏仁核画像区 — 行为画像与余弦相似度异常检测",
        "role": "monitor",
        "trainable": False,
        "call_method": "profile",
        "description": "请求者行为画像+余弦相似度异常检测",
    }

    def __init__(
        self,
        name: str = "behavior_profiler",
        config: Dict[str, Any] = None,
    ):
        super().__init__(name=name, config=config)
        self._dim: int = 4
        self._profiles: Dict[str, Dict[str, Any]] = {}
        self._anomaly_threshold: float = float(
            self.config.get("anomaly_threshold", 0.85))
        self._min_samples: int = int(
            self.config.get("min_samples", 10))
        self._agg_history: Dict[str, Dict[str, deque]] = defaultdict(
            lambda: {
                "freqs": deque(maxlen=100),
                "lengths": deque(maxlen=100),
                "endpoints": deque(maxlen=100),
                "errors": deque(maxlen=100),
            })
        self._global_endpoint_freq: Dict[str, int] = defaultdict(int)
        self._total_requests: int = 0

    def _compute_entropy(self, counts: Dict[str, int],
                         total: int) -> float:
        if total == 0:
            return 0.0
        entropy = 0.0
        for c in counts.values():
            if c > 0:
                p = c / total
                entropy -= p * math.log2(p)
        return entropy

    def _build_vector(self, requester_id: str) -> np.ndarray:
        agg = self._agg_history[requester_id]
        freqs = agg["freqs"]
        lengths = agg["lengths"]
        endpoints = agg["endpoints"]
        errors = agg["errors"]

        req_freq = len(freqs) / max(
            (freqs[-1] - freqs[0]) if len(freqs) >= 2 else 1.0, 1.0)
        avg_payload = float(np.mean(lengths)) if lengths else 0.0

        ep_counts: Dict[str, int] = defaultdict(int)
        for ep in endpoints:
            ep_counts[ep] += 1
        ep_entropy = self._compute_entropy(
            ep_counts, len(endpoints)) if endpoints else 0.0

        err_count = sum(1 for e in errors if e)
        error_ratio = err_count / len(errors) if errors else 0.0

        return np.array(
            [req_freq, avg_payload, ep_entropy, error_ratio],
            dtype=np.float64)

    def update_profile(self, requester_id: str,
                       request_data: Dict[str, Any]) -> None:
        now = time.time()
        payload_len = float(
            request_data.get("payload_len", 0))
        endpoint = str(request_data.get("endpoint", "/"))
        is_error = bool(request_data.get("is_error", False))

        agg = self._agg_history[requester_id]
        agg["freqs"].append(now)
        agg["lengths"].append(payload_len)
        agg["endpoints"].append(endpoint)
        agg["errors"].append(is_error)

        self._global_endpoint_freq[endpoint] += 1
        self._total_requests += 1

        vec = self._build_vector(requester_id)
        profile = self._profiles.get(requester_id)
        if profile is None:
            self._profiles[requester_id] = {
                "mean_vec": vec.copy(),
                "sample_count": 1,
                "last_seen": now,
                "anomaly_count": 0,
            }
            return

        profile["sample_count"] += 1
        profile["last_seen"] = now
        alpha = 0.1
        profile["mean_vec"] = (
            alpha * vec + (1 - alpha) * profile["mean_vec"])

    def is_anomaly(self, requester_id: str) -> bool:
        profile = self._profiles.get(requester_id)
        if profile is None or profile["sample_count"] < self._min_samples:
            return False
        current = self._build_vector(requester_id)
        mean_vec = profile["mean_vec"]
        norm_c = float(np.linalg.norm(current))
        norm_m = float(np.linalg.norm(mean_vec))
        if norm_c < 1e-8 or norm_m < 1e-8:
            return False
        similarity = float(
            np.dot(current, mean_vec) / (norm_c * norm_m))
        is_anomaly_flag = similarity < self._anomaly_threshold
        if is_anomaly_flag:
            profile["anomaly_count"] += 1
        return is_anomaly_flag

    def get_profile(self, requester_id: str) -> Optional[Dict[str, Any]]:
        profile = self._profiles.get(requester_id)
        if profile is None:
            return None
        return {
            "mean_vec": profile["mean_vec"].tolist(),
            "sample_count": profile["sample_count"],
            "anomaly_count": profile["anomaly_count"],
            "last_seen": profile["last_seen"],
        }

    def get_stats(self) -> Dict[str, Any]:
        total_profiles = len(self._profiles)
        anomaly_count = sum(
            p["anomaly_count"] for p in self._profiles.values())
        global_ep_entropy = self._compute_entropy(
            self._global_endpoint_freq, self._total_requests)
        return {
            "total_profiles": total_profiles,
            "total_anomalies": anomaly_count,
            "total_requests": self._total_requests,
            "global_endpoint_entropy": round(global_ep_entropy, 4),
            "anomaly_threshold": self._anomaly_threshold,
        }


class SecurityScorer(BaseModule):
    """综合安全评分器

    综合 blocked/passed 比率、攻击类型分布、
    加密状态、限流触发次数 → 输出 0-100 安全评分
    """
    _tiandao_meta = {
        "name": "security_scorer",
        "brain_region": "ventromedial_pfc_security",
        "brain_function": "腹内侧前额叶 — 综合安全评分与威胁评级",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "score",
        "description": "综合安全评分0-100",
    }

    def __init__(
        self,
        name: str = "security_scorer",
        config: Dict[str, Any] = None,
    ):
        super().__init__(name=name, config=config)
        self._blocked_total: int = 0
        self._passed_total: int = 0
        self._attack_distribution: Dict[str, int] = defaultdict(int)
        self._rate_limit_triggers: int = 0
        self._encryption_active: bool = False
        self._ddos_alerts: int = 0
        self._anomaly_alerts: int = 0
        self._score_history: deque = deque(maxlen=100)

    def record_blocked(self, reason: str = "unknown") -> None:
        self._blocked_total += 1
        key = reason.split(":")[0].strip() if ":" in reason else reason
        self._attack_distribution[key] += 1

    def record_passed(self) -> None:
        self._passed_total += 1

    def record_rate_limit_trigger(self) -> None:
        self._rate_limit_triggers += 1

    def set_encryption_status(self, active: bool) -> None:
        self._encryption_active = active

    def sync_from_rate_limiter(
            self, stats: Dict[str, Any]) -> None:
        self._ddos_alerts = int(stats.get("ddos_alerts", 0))

    def sync_from_profiler(self, stats: Dict[str, Any]) -> None:
        self._anomaly_alerts = int(stats.get("total_anomalies", 0))

    def compute_score(self) -> float:
        total = self._blocked_total + self._passed_total
        if total == 0:
            return 100.0

        block_ratio = self._blocked_total / total
        block_penalty = min(block_ratio * 50.0, 40.0)

        ddos_penalty = min(self._ddos_alerts * 0.5, 15.0)

        anomaly_penalty = min(self._anomaly_alerts * 0.3, 10.0)

        rate_limit_penalty = min(
            self._rate_limit_triggers * 0.1, 5.0)

        unencrypted_penalty = 10.0 if not self._encryption_active else 0.0

        attack_count = len(self._attack_distribution)
        diversity_penalty = min((attack_count - 1) * 3.0, 15.0) \
            if attack_count > 1 else 0.0

        score = 100.0 - (
            block_penalty + ddos_penalty + anomaly_penalty +
            rate_limit_penalty + unencrypted_penalty +
            diversity_penalty)
        score = max(0.0, min(100.0, score))
        self._score_history.append(score)
        return round(score, 2)

    def get_report(self) -> Dict[str, Any]:
        total = self._blocked_total + self._passed_total
        latest_scores = list(self._score_history)[-10:]
        trend = "stable"
        if len(latest_scores) >= 5:
            if latest_scores[-1] < latest_scores[0] - 3:
                trend = "declining"
            elif latest_scores[-1] > latest_scores[0] + 3:
                trend = "improving"

        return {
            "current_score": self.compute_score(),
            "trend": trend,
            "total_checks": total,
            "blocked": self._blocked_total,
            "passed": self._passed_total,
            "block_ratio": round(
                self._blocked_total / max(total, 1), 4),
            "ddos_alerts": self._ddos_alerts,
            "anomaly_alerts": self._anomaly_alerts,
            "rate_limit_triggers": self._rate_limit_triggers,
            "encryption_active": self._encryption_active,
            "attack_distribution": dict(self._attack_distribution),
            "score_history": list(self._score_history)[-20:],
        }

    def get_stats(self) -> Dict[str, Any]:
        return self.get_report()


__all__ = [
    "AdaptiveRateLimiter",
    "BehaviorProfiler",
    "SecurityScorer",
]
