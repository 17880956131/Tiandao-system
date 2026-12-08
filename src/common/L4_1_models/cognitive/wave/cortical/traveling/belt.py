
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.traveling_wave_types import TravelingWaveState

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_DELTA_LOW, _DELTA_HIGH = 0.5, 4.0
_THETA_LOW, _THETA_HIGH = 4.0, 8.0
_ALPHA_LOW, _ALPHA_HIGH = 8.0, 13.0
_BETA_LOW, _BETA_HIGH = 14.0, 32.0
_GAMMA_LOW, _GAMMA_HIGH = 30.0, 100.0
_EEG_SAMPLING_RATE = 256.0

# P2-5: 五频段脑电波映射表
EEG_BANDS = {
    "delta": (_DELTA_LOW, _DELTA_HIGH, "深度睡眠/无意识处理"),
    "theta": (_THETA_LOW, _THETA_HIGH, "注意力/感知编码/前向传播"),
    "alpha": (_ALPHA_LOW, _ALPHA_HIGH, "安静清醒/放松状态"),
    "beta":  (_BETA_LOW, _BETA_HIGH, "警觉/逻辑思维/后向传播"),
    "gamma": (_GAMMA_LOW, _GAMMA_HIGH, "意识整合/40Hz多模态绑定"),
}


@dataclass
class WavefrontSnapshot:
    wave_type: str = ""
    direction: str = ""
    frequency_hz: float = 0.0
    amplitude: float = 0.0
    phase_rad: float = 0.0
    speed_m_per_s: float = 0.0
    velocity: float = 0.0
    predicted_delay_ms: float = 0.0
    electrodes: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "wave_type": self.wave_type, "direction": self.direction,
            "frequency_hz": round(self.frequency_hz, 2),
            "amplitude": round(self.amplitude, 4),
            "phase_rad": round(self.phase_rad, 2),
            "speed": round(self.speed_m_per_s, 1),
            "velocity": round(self.velocity, 4),
            "predicted_delay_ms": round(self.predicted_delay_ms, 1),
        }


class CorticalTravelingWaveBelt(BaseModule):

    def __init__(self, n_electrodes: int = 32,
                  electrode_spacing_mm: float = 22.0,
                  axis_length_cm: float = 20.0,
                  sampling_rate_hz: float = _EEG_SAMPLING_RATE):
        self.n_electrodes = n_electrodes
        self.electrode_spacing_mm = electrode_spacing_mm
        self.axis_length_cm = axis_length_cm
        self.sampling_rate_hz = sampling_rate_hz

        self._spatial_grid: Optional[Any] = None
        self._x_positions = np.linspace(0.0, axis_length_cm, n_electrodes)

        self._phase_buffer: Dict[str, np.ndarray] = {
            "delta_fw": np.zeros(n_electrodes, dtype=np.float32),
            "theta_fw": np.zeros(n_electrodes, dtype=np.float32),
            "alpha_cw": np.zeros(n_electrodes, dtype=np.float32),
            "beta_fb":  np.zeros(n_electrodes, dtype=np.float32),
            "gamma_gb": np.zeros(n_electrodes, dtype=np.float32),
        }
        self._amplitude_buffer: Dict[str, np.ndarray] = {
            "delta_fw": np.zeros(n_electrodes, dtype=np.float32),
            "theta_fw": np.zeros(n_electrodes, dtype=np.float32),
            "alpha_cw": np.zeros(n_electrodes, dtype=np.float32),
            "beta_fb":  np.zeros(n_electrodes, dtype=np.float32),
            "gamma_gb": np.zeros(n_electrodes, dtype=np.float32),
        }
        self._t = 0.0
        self._history: List[TravelingWaveState] = []
        self._max_history = 500

    def bind_spatial_grid(self, grid: Any):
        self._spatial_grid = grid

    def _generate_wavefield(self, freq_hz: float, amplitude: float,
                              phase_0: float, k: float, n_samples: int,
                              noise_std: float = 0.05) -> np.ndarray:
        t = np.arange(n_samples, dtype=np.float32) / self.sampling_rate_hz
        field = np.zeros((n_samples, self.n_electrodes), dtype=np.float32)
        for j in range(self.n_electrodes):
            x = self._x_positions[j] / 100.0
            field[:, j] = amplitude * np.sin(
                2.0 * np.pi * freq_hz * t - k * x + phase_0,
            ) + np.random.randn(n_samples).astype(np.float32) * noise_std * amplitude
        return field

    def derive_wavefront(self, signal: np.ndarray,
                           freq_range: Tuple[float, float],
                           wave_label: str) -> Optional[WavefrontSnapshot]:
        if signal.ndim != 2 or signal.shape[1] < 4:
            return None

        n_samples, n_elec = signal.shape
        dt = 1.0 / self.sampling_rate_hz
        freqs = np.fft.rfftfreq(n_samples, d=dt)
        fft = np.fft.rfft(signal, axis=0)

        f_low, f_high = freq_range
        band_mask = (freqs >= f_low) & (freqs <= f_high)
        if not band_mask.any():
            return None

        band_power = np.abs(fft[band_mask, :]).mean(axis=0)

        dominant_idx = int(np.argmax(np.abs(fft[band_mask, :]).sum(axis=1)))
        dom_freq = freqs[band_mask][dominant_idx]
        dom_fft = fft[band_mask][dominant_idx, :]
        phases = np.angle(dom_fft)
        amplitudes = np.abs(dom_fft)

        phase_diff = np.diff(np.unwrap(phases))
        phase_gradient = np.median(phase_diff) if len(phase_diff) > 0 else 0.0

        direction = "forward" if phase_gradient < -0.005 else "backward" if phase_gradient > 0.005 else "standing"
        k = abs(phase_gradient) / (self.electrode_spacing_mm / 1000.0)
        speed_ms = (2.0 * np.pi * dom_freq / k) if k > 1e-6 else 0.0

        amp = float(np.mean(amplitudes))

        latency_per_cm = 1000.0 / speed_ms if speed_ms > 0.01 else 0.0
        predicted_delay = latency_per_cm * self.axis_length_cm

        return WavefrontSnapshot(
            wave_type=wave_label,
            direction=direction,
            frequency_hz=float(dom_freq),
            amplitude=amp,
            phase_rad=float(np.mean(phases)),
            speed_m_per_s=speed_ms,
            velocity=float(phase_gradient),
            predicted_delay_ms=predicted_delay,
            electrodes=list(range(n_elec)),
        )

    def process_frame(self, eeg_signal: np.ndarray = None,
                        action_phase: str = "idle",
                        reaction_time_ms: float = 0.0,
                        consciousness_level: float = 1.0,
                        sleep_stage: str = "wake") -> TravelingWaveState:
        self._t += 1.0 / self.sampling_rate_hz

        if eeg_signal is None:
            n_samples = int(self.sampling_rate_hz * 0.5)
            eeg_signal = np.random.randn(n_samples, self.n_electrodes).astype(
                np.float32,
            ) * 0.01
        elif eeg_signal.ndim == 1:
            # [P45] 单通道 EEG 适配：广播到 n_electrodes（每电极同一信号，保留原始区分度）
            # 此前 1D 输入在 theta_wave 合成处广播崩溃（(200,) vs (200,32)）
            n_samples = int(eeg_signal.shape[0])
            eeg_signal = np.repeat(
                eeg_signal[:, None], self.n_electrodes, axis=1,
            ).astype(np.float32)

        theta_fw = None
        beta_fb = None
        delta_sync = None
        alpha_idle = None
        gamma_binding = None

        if action_phase in ("pre_action", "action"):
            theta_k = 1.5 + np.random.rand() * 0.8
            theta_amp = 0.15 + np.random.rand() * 0.10
            theta_wave = self._generate_wavefield(
                freq_hz=4.0, amplitude=theta_amp,
                phase_0=np.random.rand() * np.pi,
                k=theta_k, n_samples=eeg_signal.shape[0],
            )
            eeg_signal = eeg_signal * 0.3 + theta_wave * 0.7
            theta_fw = self.derive_wavefront(
                eeg_signal, (_THETA_LOW, _THETA_HIGH), "theta_forward",
            )

        if action_phase in ("post_action", "reset"):
            beta_k = -2.0 - np.random.rand() * 1.0
            beta_amp = 0.10 + np.random.rand() * 0.08
            beta_wave = self._generate_wavefield(
                freq_hz=22.0, amplitude=beta_amp,
                phase_0=np.random.rand() * np.pi,
                k=beta_k, n_samples=eeg_signal.shape[0],
            )
            eeg_signal = eeg_signal * 0.3 + beta_wave * 0.7
            beta_fb = self.derive_wavefront(
                eeg_signal, (_BETA_LOW, _BETA_HIGH), "beta_backward",
            )

        if sleep_stage in ("deep_sleep", "sws") or action_phase == "sleep_consolidation":
            delta_amp = 0.25 + np.random.rand() * 0.15
            delta_wave = self._generate_wavefield(
                freq_hz=1.5, amplitude=delta_amp,
                phase_0=np.random.rand() * np.pi,
                k=0.3 + np.random.rand() * 0.3,
                n_samples=eeg_signal.shape[0],
                noise_std=0.02,
            )
            eeg_signal = eeg_signal * 0.2 + delta_wave * 0.8
            delta_sync = self.derive_wavefront(
                eeg_signal, (_DELTA_LOW, _DELTA_HIGH), "delta_slow",
            )

        if action_phase in ("idle", "resting") or sleep_stage == "rest":
            alpha_amp = 0.12 + np.random.rand() * 0.08
            alpha_wave = self._generate_wavefield(
                freq_hz=10.0, amplitude=alpha_amp,
                phase_0=np.random.rand() * np.pi,
                k=0.8 + np.random.rand() * 0.5,
                n_samples=eeg_signal.shape[0],
                noise_std=0.03,
            )
            eeg_signal = eeg_signal * 0.4 + alpha_wave * 0.6
            alpha_idle = self.derive_wavefront(
                eeg_signal, (_ALPHA_LOW, _ALPHA_HIGH), "alpha_idle",
            )

        if consciousness_level > 0.7 and action_phase not in ("sleep_consolidation",):
            gamma_amp = (0.06 + np.random.rand() * 0.04) * consciousness_level
            gamma_wave = self._generate_wavefield(
                freq_hz=40.0, amplitude=gamma_amp,
                phase_0=np.random.rand() * np.pi,
                k=3.0 + np.random.rand() * 1.5,
                n_samples=eeg_signal.shape[0],
                noise_std=0.08,
            )
            eeg_signal = eeg_signal * 0.7 + gamma_wave * 0.3
            gamma_binding = self.derive_wavefront(
                eeg_signal, (_GAMMA_LOW, _GAMMA_HIGH), "gamma_binding",
            )

        wave_power: Dict[str, float] = {}
        for label, band in [
            ("delta", (_DELTA_LOW, _DELTA_HIGH)),
            ("theta", (_THETA_LOW, _THETA_HIGH)),
            ("alpha", (_ALPHA_LOW, _ALPHA_HIGH)),
            ("beta", (_BETA_LOW, _BETA_HIGH)),
            ("gamma", (_GAMMA_LOW, _GAMMA_HIGH)),
        ]:
            dt = 1.0 / self.sampling_rate_hz
            freqs = np.fft.rfftfreq(eeg_signal.shape[0], d=dt)
            fft = np.fft.rfft(eeg_signal, axis=0)
            mask = (freqs >= band[0]) & (freqs <= band[1])
            wave_power[label] = float(
                np.abs(fft[mask, :]).mean(),
            ) if mask.any() else 0.0

        coupling = 0.0
        if "theta" in wave_power and "beta" in wave_power:
            coupling = (
                wave_power["theta"] / (wave_power["beta"] + 1e-8)
            )

        gamma_beta_coupling = 0.0
        if "gamma" in wave_power and "beta" in wave_power:
            gamma_beta_coupling = (
                wave_power["gamma"] / (wave_power["beta"] + 1e-8)
            )

        rt_pred = 0.0
        if theta_fw and theta_fw.predicted_delay_ms > 0:
            rt_pred = theta_fw.predicted_delay_ms + 150.0 + np.random.randn() * 30

        mem_update = 0.0
        if beta_fb and beta_fb.amplitude > 0:
            mem_update = min(1.0, beta_fb.amplitude * 5.0)

        if delta_sync and delta_sync.amplitude > 0:
            mem_update = max(mem_update, min(1.0, delta_sync.amplitude * 2.0))

        sleep_depth = 0.0
        if wave_power.get("delta", 0) > 0:
            total_power = sum(wave_power.values()) + 1e-8
            sleep_depth = min(1.0, wave_power["delta"] / total_power * 2.5)

        default_mode_activity = 0.0
        if wave_power.get("alpha", 0) > 0:
            total_power = sum(wave_power.values()) + 1e-8
            default_mode_activity = min(1.0, wave_power["alpha"] / total_power * 3.0)

        consciousness_coherence = 0.0
        if gamma_binding and gamma_binding.amplitude > 0:
            consciousness_coherence = min(1.0, gamma_binding.amplitude * 8.0) * consciousness_level

        if action_phase in ("post_action", "reset") and mem_update > 0.3:
            if self._spatial_grid and hasattr(self._spatial_grid, "apply_decay"):
                self._spatial_grid.apply_decay(rate=0.05)

        state = TravelingWaveState(
            forward_theta=theta_fw,
            backward_beta=beta_fb,
            delta_sync=delta_sync,
            alpha_idle=alpha_idle,
            gamma_binding=gamma_binding,
            wave_power=wave_power,
            cross_frequency_coupling=round(coupling, 4),
            reaction_time_pred_ms=round(rt_pred, 1),
            memory_update_strength=round(mem_update, 4),
            consciousness_coherence=round(consciousness_coherence, 4),
            sleep_depth=round(sleep_depth, 4),
            default_mode_activity=round(default_mode_activity, 4),
            timestamp=self._t,
        )

        self._history.append(state)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        return state

    def predict_reaction_time(self) -> float:
        recent = [s for s in self._history[-20:]
                   if s.reaction_time_pred_ms > 0]
        if not recent:
            return 300.0
        return float(np.mean([s.reaction_time_pred_ms for s in recent]))

    def get_wave_statistics(self, window: int = 50) -> Dict[str, Any]:
        recent = self._history[-window:] if self._history else self._history
        theta_counts = sum(1 for s in recent if s.forward_theta)
        beta_counts = sum(1 for s in recent if s.backward_beta)
        delta_counts = sum(1 for s in recent if s.delta_sync)
        alpha_counts = sum(1 for s in recent if s.alpha_idle)
        gamma_counts = sum(1 for s in recent if s.gamma_binding)
        fw_speeds = [s.forward_theta.speed_m_per_s for s in recent
                       if s.forward_theta and s.forward_theta.speed_m_per_s > 0]
        fb_speeds = [s.backward_beta.speed_m_per_s for s in recent
                       if s.backward_beta and s.backward_beta.speed_m_per_s > 0]
        delta_speeds = [s.delta_sync.speed_m_per_s for s in recent
                         if s.delta_sync and s.delta_sync.speed_m_per_s > 0]
        gamma_speeds = [s.gamma_binding.speed_m_per_s for s in recent
                         if s.gamma_binding and s.gamma_binding.speed_m_per_s > 0]

        avg_wave_power = {}
        for band in ["delta", "theta", "alpha", "beta", "gamma"]:
            powers = [s.wave_power.get(band, 0.0) for s in recent]
            avg_wave_power[band] = round(float(np.mean(powers)), 6) if powers else 0.0

        return {
            "n_frames": len(recent),
            "theta_forward_ratio": round(theta_counts / max(len(recent), 1), 3),
            "beta_backward_ratio": round(beta_counts / max(len(recent), 1), 3),
            "delta_sync_ratio": round(delta_counts / max(len(recent), 1), 3),
            "alpha_idle_ratio": round(alpha_counts / max(len(recent), 1), 3),
            "gamma_binding_ratio": round(gamma_counts / max(len(recent), 1), 3),
            "theta_speed_avg_ms": round(float(np.mean(fw_speeds)), 1) if fw_speeds else 0,
            "beta_speed_avg_ms": round(float(np.mean(fb_speeds)), 1) if fb_speeds else 0,
            "delta_speed_avg_ms": round(float(np.mean(delta_speeds)), 1) if delta_speeds else 0,
            "gamma_speed_avg_ms": round(float(np.mean(gamma_speeds)), 1) if gamma_speeds else 0,
            "predicted_rt_ms": round(self.predict_reaction_time(), 1),
            "coupling_avg": round(float(np.mean([
                s.cross_frequency_coupling for s in recent
            ])), 4),
            "memory_update_avg": round(float(np.mean([
                s.memory_update_strength for s in recent
            ])), 4),
            "consciousness_coherence_avg": round(float(np.mean([
                s.consciousness_coherence for s in recent
            ])), 4),
            "sleep_depth_avg": round(float(np.mean([
                s.sleep_depth for s in recent
            ])), 4),
            "default_mode_activity_avg": round(float(np.mean([
                s.default_mode_activity for s in recent
            ])), 4),
            "band_power": avg_wave_power,
        }

    def to_cognitive_injection(self) -> Dict[str, Any]:
        stats = self.get_wave_statistics()
        recent = self._history[-50:] if self._history else self._history
        theta_phase = 0.0
        beta_phase = 0.0
        delta_phase = 0.0
        alpha_phase = 0.0
        gamma_phase = 0.0
        for s in recent:
            if s.forward_theta:
                theta_phase = s.forward_theta.phase_rad
            if s.backward_beta:
                beta_phase = s.backward_beta.phase_rad
            if s.delta_sync:
                delta_phase = s.delta_sync.phase_rad
            if s.alpha_idle:
                alpha_phase = s.alpha_idle.phase_rad
            if s.gamma_binding:
                gamma_phase = s.gamma_binding.phase_rad

        return {
            "cortical_traveling_wave": {
                "pn_as_aligned": True,
                "five_band_enabled": True,
                "forward_theta": {
                    "frequency_range": [_THETA_LOW, _THETA_HIGH],
                    "direction": "occipital_to_frontal",
                    "role": "memory_to_action",
                    "predicted_rt_ms": stats["predicted_rt_ms"],
                    "phase_rad": round(theta_phase, 3),
                    "ratio": stats["theta_forward_ratio"],
                },
                "backward_beta": {
                    "frequency_range": [_BETA_LOW, _BETA_HIGH],
                    "direction": "frontal_to_occipital",
                    "role": "post_action_update",
                    "phase_rad": round(beta_phase, 3),
                    "memory_update": stats["memory_update_avg"],
                    "ratio": stats["beta_backward_ratio"],
                },
                "delta_sync": {
                    "frequency_range": [_DELTA_LOW, _DELTA_HIGH],
                    "direction": "global",
                    "role": "deep_sleep_memory_consolidation",
                    "phase_rad": round(delta_phase, 3),
                    "ratio": stats["delta_sync_ratio"],
                    "sleep_depth": stats["sleep_depth_avg"],
                },
                "alpha_idle": {
                    "frequency_range": [_ALPHA_LOW, _ALPHA_HIGH],
                    "direction": "posterior_to_anterior",
                    "role": "resting_state_default_mode",
                    "phase_rad": round(alpha_phase, 3),
                    "ratio": stats["alpha_idle_ratio"],
                    "default_mode_activity": stats["default_mode_activity_avg"],
                },
                "gamma_binding": {
                    "frequency_range": [_GAMMA_LOW, _GAMMA_HIGH],
                    "direction": "local_circuit",
                    "role": "consciousness_multimodal_binding",
                    "phase_rad": round(gamma_phase, 3),
                    "ratio": stats["gamma_binding_ratio"],
                    "consciousness_coherence": stats["consciousness_coherence_avg"],
                },
                "cross_frequency_coupling": stats["coupling_avg"],
                "band_power": stats["band_power"],
                "eeg_bands": EEG_BANDS,
            },
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_electrodes": self.n_electrodes,
            "axis_length_cm": self.axis_length_cm,
            "sampling_rate_hz": self.sampling_rate_hz,
            "history_frames": len(self._history),
            **self.get_wave_statistics(),
        }


__all__ = [
    "CorticalTravelingWaveBelt", "WavefrontSnapshot",
    "TravelingWaveState",
]
