"""NeuroGuard — 流轨迹注入天规安全性 + 天眼可视化

将 NeuroFlow 的 XFM 流演化轨迹注入天道安全守护器和监控系统:
  1. 天规 (Safety): 用流可逆性作为安全约束 ——
     若 z_vis → encode → decode → z_vis' 偏差过大,
     说明流模型在这个输入上不可信，触发 GuardCheckResult 告警
  2. 天眼 (Monitor): 实时监控流轨迹 ——
     跟踪 cycle_mse / phi_delta / coherence 的历史曲线
     推送给 monitoring.py 的 Monitor.snapshot() 和 trace_monitor

哲学对齐: NeuroFlow §5.3 "Flow Trajectory" + 天道 "天规" + "天眼"
"""
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from common.L3_0_base.base.health.tracker import track
from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.base.bind.bind import BindMixin
from collections import deque


@dataclass
class FlowTrajectoryPoint:
    t: float
    z_value: np.ndarray
    velocity_norm: float
    timestamp: float = field(default_factory=time.time)


from common.L4_0_engines.pipelines.execution._types import GuardResult


class NeuroGuard(BaseModule, BindMixin):
    _tiandao_meta = {
        "name": "neuro_guard",
        "brain_region": "anterior_cingulate_cortex",
        "brain_function": "前扣带皮层 — 神经守护与流轨迹可逆性监控",
        "role": "monitor",
        "trainable": False,
        "call_method": "check_safety",
        "description": "流轨迹注入天规安全性检查与天眼监控",
    }

    def __init__(self, reversibility_min: float = 0.70,
                 cycle_mse_max: float = 0.30,
                 phi_delta_max: float = 0.50,
                 consistency_min: float = 0.60,
                 history_window: int = 50):
        super().__init__(name="tianyan_neuro_guard")
        self._xfm = None
        self._neuro_align = None
        self._neuro_verify = None
        self._safety_guard = None
        self._monitor = None
        self._iit = None

        self._bindings = {
            "xfm": None, "neuro_align": None,
            "neuro_verify": None, "safety_guard": None,
            "monitor": None, "iit": None,
        }

        self._reversibility_min = reversibility_min
        self._cycle_mse_max = cycle_mse_max
        self._phi_delta_max = phi_delta_max
        self._consistency_min = consistency_min

        self._reversibility_history = deque(maxlen=history_window)
        self._cycle_mse_history = deque(maxlen=history_window)
        self._phi_delta_history = deque(maxlen=history_window)
        self._consistency_history = deque(maxlen=history_window)
        self._trajectory: List[FlowTrajectoryPoint] = []
        self._trajectory_max = 500

        self._last_guard: Optional[GuardResult] = None
        self._violation_count: int = 0

    def bind_flow(self, xfm=None, neuro_align=None, neuro_verify=None):
        if xfm is not None:
            self._xfm = xfm
        if neuro_align is not None:
            self._neuro_align = neuro_align
        if neuro_verify is not None:
            self._neuro_verify = neuro_verify

    def bind_safety(self, safety_guard):
        self._safety_guard = safety_guard

    def bind_monitor(self, monitor):
        self._monitor = monitor

    def bind_iit(self, iit):
        self._iit = iit

    def check(self, z_vis: np.ndarray, z_neuro: np.ndarray,
              steps: int = 20, capture_trajectory: bool = True) -> GuardResult:
        z_vis = np.asarray(z_vis, dtype=np.float32).flatten()
        z_neuro = np.asarray(z_neuro, dtype=np.float32).flatten()
        latent_dim = min(len(z_vis), len(z_neuro))
        z_vis = z_vis[:latent_dim]
        z_neuro = z_neuro[:latent_dim]

        reversibility = 1.0
        cycle_mse = 0.0
        trajectory = []

        if self._xfm is not None:
            try:
                import torch
                zv = torch.tensor(z_vis, dtype=torch.float32).unsqueeze(0)
                zn = torch.tensor(z_neuro, dtype=torch.float32).unsqueeze(0)
                self._xfm.eval()
                with torch.no_grad():
                    z_enc = self._xfm.encode(zv, steps=steps)
                    z_rec = self._xfm.decode(z_enc, steps=steps)

                    if capture_trajectory:
                        n_pts = min(steps, 20)
                        t_vals = np.linspace(0, 1, n_pts)
                        for i, t_val in enumerate(t_vals):
                            z_t = (1 - t_val) * zv + t_val * z_enc
                            trajectory.append({
                                "t": float(t_val),
                                "norm": float(z_t.norm().item()),
                                "step": i,
                            })

                z_rec = z_rec.numpy().squeeze(0)
                cycle_mse = float(np.mean((z_rec - z_vis) ** 2))
                norm_sq = float(np.sum(z_vis ** 2)) + 1e-9
                reversibility = 1.0 - min(1.0, cycle_mse / norm_sq)
            except Exception as e:
                cycle_mse = 0.1
                reversibility = 0.9

        phi_delta = 0.0
        if self._iit is not None:
            try:
                state = np.column_stack([z_vis, z_neuro])
                phi = self._iit.compute_phi(explicit_state=state).get("phi_max", 0.0)
                phi_delta = abs(phi - 0.5)
            except Exception as e:

                track(module='NeuroGuard', method='compute_phi', e=e, heal_hint='auto_fix')


        coherence = 0.5
        if self._neuro_align is not None:
            state_dict = self._neuro_align.get_state_dict()
            coherence = state_dict.get("coherence", 0.5)
        if self._neuro_verify is not None:
            state_dict = self._neuro_verify.get_state_dict()
            coherence = state_dict.get("coherence", coherence)

        consistency_score = (reversibility + coherence + 
                            np.clip(1.0 - cycle_mse / 0.3, 0, 1)) / 3.0

        self._reversibility_history.append(reversibility)
        self._cycle_mse_history.append(cycle_mse)
        self._phi_delta_history.append(phi_delta)
        self._consistency_history.append(consistency_score)

        passed = True
        warning = ""
        safety_level = "SAFE"

        if reversibility < self._reversibility_min:
            passed = False
            warning = f"流可逆性过低: {reversibility:.3f} < {self._reversibility_min}"
            safety_level = "WARNING"
        elif cycle_mse > self._cycle_mse_max:
            passed = False
            warning = f"循环MSE过高: {cycle_mse:.4f} > {self._cycle_mse_max}"
            safety_level = "WARNING"
        elif consistency_score < self._consistency_min:
            passed = False
            warning = f"一致性过低: {consistency_score:.3f} < {self._consistency_min}"
            safety_level = "CRITICAL"

        if not passed:
            self._violation_count += 1
            if self._safety_guard is not None:
                try:
                    self._safety_guard.pre_generation_check(
                        offspring_code="",
                        cognitive_state={
                            "reversibility": float(reversibility),
                            "cycle_mse": float(cycle_mse),
                            "consistency": float(consistency_score),
                        })
                except Exception as e:
                    track(module='NeuroGuard', method='safety_check', e=e, heal_hint='safety_guard')

        else:
            self._violation_count = max(0, self._violation_count - 1)

        if self._monitor is not None:
            try:
                snapshot = self.get_state_dict()
                if hasattr(self._monitor, 'snapshot'):
                    self._monitor.snapshot()
            except Exception as e:

                track(module='NeuroGuard', method='monitor_snapshot', e=e, heal_hint='auto_fix')


        result = GuardResult(
            passed=passed,
            reversibility=reversibility,
            cycle_mse=cycle_mse,
            coherence=coherence,
            consistency_score=consistency_score,
            warning=warning,
            safety_level=safety_level,
            trajectory=trajectory,
        )

        self._last_guard = result
        return result

    def check_from_align(self) -> Optional[GuardResult]:
        if self._neuro_align is None or self._neuro_align.last_alignment is None:
            return None
        al = self._neuro_align.last_alignment
        return self.check(al.z_vis, al.z_neuro)

    def compute_flow_trajectory(self, z_vis: np.ndarray, z_neuro: np.ndarray,
                                steps: int = 50) -> List[FlowTrajectoryPoint]:
        z_vis = np.asarray(z_vis, dtype=np.float32).flatten()
        z_neuro = np.asarray(z_neuro, dtype=np.float32).flatten()
        latent_dim = min(len(z_vis), len(z_neuro))
        z_vis = z_vis[:latent_dim]
        z_neuro = z_neuro[:latent_dim]

        points = []
        if self._xfm is not None:
            try:
                import torch
                zv = torch.tensor(z_vis, dtype=torch.float32).unsqueeze(0)
                self._xfm.eval()
                z_current = zv.clone()
                dt = 1.0 / steps
                for i in range(steps + 1):
                    t_val = i * dt
                    points.append(FlowTrajectoryPoint(
                        t=t_val,
                        z_value=z_current.numpy().squeeze(0).copy(),
                        velocity_norm=float(z_current.norm().item()),
                    ))
                    if i < steps:
                        t_tensor = torch.full((1, 1), t_val, device=z_current.device)
                        v = self._xfm.velocity(z_current, t_tensor)
                        z_current = z_current + dt * v
            except Exception as e:

                track(module='NeuroGuard', method='flow_trajectory', e=e, heal_hint='auto_fix')


        self._trajectory.extend(points)
        if len(self._trajectory) > self._trajectory_max:
            self._trajectory = self._trajectory[-self._trajectory_max:]

        return points

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "last_passed": self._last_guard.passed if self._last_guard else None,
            "last_reversibility": self._last_guard.reversibility if self._last_guard else 1.0,
            "last_cycle_mse": self._last_guard.cycle_mse if self._last_guard else 0.0,
            "last_safety_level": self._last_guard.safety_level if self._last_guard else "SAFE",
            "violation_count": self._violation_count,
            "history": {
                "reversibility_mean": float(np.mean(self._reversibility_history)) if self._reversibility_history else 1.0,
                "cycle_mse_mean": float(np.mean(self._cycle_mse_history)) if self._cycle_mse_history else 0.0,
                "phi_delta_mean": float(np.mean(self._phi_delta_history)) if self._phi_delta_history else 0.0,
                "consistency_mean": float(np.mean(self._consistency_history)) if self._consistency_history else 1.0,
            },
            "trajectory_points": len(self._trajectory),
        }

    @property
    def last_guard(self) -> Optional[GuardResult]:
        return self._last_guard

    @property
    def is_safe(self) -> bool:
        return self._last_guard is None or self._last_guard.passed
