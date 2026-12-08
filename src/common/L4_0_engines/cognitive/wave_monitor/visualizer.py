# -*- coding: utf-8 -*-
"""
认知波值可视化器

依赖关系（单向）:
  wave_monitor (类型定义, definitions/types/)
      ↓
  visualizer (可视化)
      ↓
  analyzer (安全接线)
      ↓
  core (核心) ← 不再反向依赖 analyzer
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.wave_monitor import (
    CognitiveWaveState,
    WaveDiffResult,
)
from common.L1_0_definitions.constants.path_constants import DATA_DIR
import logging
_logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError as e:
    _logger.debug("visualizer 执行失败: %s", e)
    HAS_MPL = False

logger = __import__('logging').getLogger(__name__)


class WaveDiffVisualizer(BaseModule):
    """
    波值差异可视化仪表板。

    三种图表:
      - 雷达图: 6维度(能量/熵/注意力/频率X/频率Y/波动强度)预设vs实际
      - 时频热图: 频率谱随时间变化
      - 3D PCA轨迹: 预设标记+实际历史轨迹
    """

    RADAR_DIMS = ["能量", "熵", "注意力", "主频X", "主频Y", "波强×相干"]
    PCA_COMPONENTS = 3

    def __init__(self):
        self._history: List[CognitiveWaveState] = []
        self._presets: Dict[str, CognitiveWaveState] = {}
        self._pca = None
        self._pca_fitted = False

    def record(self, state: CognitiveWaveState) -> None:
        self._history.append(state)
        if len(self._history) > 500:
            self._history = self._history[-200:]

    def set_preset(self, label: str, state: CognitiveWaveState) -> None:
        self._presets[label] = state

    def render_radar(self, preset: CognitiveWaveState,
                      actual: CognitiveWaveState,
                      title: str = "预设 vs 实际 波值雷达",
                      save_path: str = "") -> Optional[str]:
        if not HAS_MPL:
            return None

        dims = self.RADAR_DIMS
        dims_angles = [n / float(len(dims)) * 2 * math.pi for n in range(len(dims))]
        dims_angles += dims_angles[:1]

        pv = preset.to_radar_vector()
        av = actual.to_radar_vector()
        pv = np.concatenate([pv, pv[:1]])
        av = np.concatenate([av, av[:1]])

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
        ax.fill(dims_angles, pv, alpha=0.2, color='#2196F3', label='预设波值')
        ax.plot(dims_angles, pv, 'o-', color='#2196F3', linewidth=2, markersize=6)
        ax.fill(dims_angles, av, alpha=0.2, color='#FF5722', label='实际波值')
        ax.plot(dims_angles, av, 's--', color='#FF5722', linewidth=2, markersize=6)

        ax.set_xticks(dims_angles[:-1])
        ax.set_xticklabels(dims, fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=7, color='gray')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=120, bbox_inches='tight')
            plt.close(fig)
            return save_path
        plt.close(fig)
        return None

    def render_heatmap(self, history: List[CognitiveWaveState],
                        preset: Optional[CognitiveWaveState] = None,
                        save_path: str = "") -> Optional[str]:
        if not HAS_MPL or len(history) < 2:
            return None

        n = min(len(history), 60)
        recent = history[-n:]

        spectra = []
        for s in recent:
            if s.frequency_spectrum is not None:
                sp = np.asarray(s.frequency_spectrum, dtype=np.float32).flatten()[:16]
            else:
                sp = np.zeros(16, dtype=np.float32)
            if len(sp) < 16:
                sp = np.pad(sp, (0, 16 - len(sp)))
            spectra.append(sp)

        data = np.array(spectra).T

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                        gridspec_kw={'height_ratios': [3, 1]})

        im = ax1.imshow(data, aspect='auto', cmap='YlOrRd',
                         extent=[0, n, 16, 0], vmin=0, vmax=1)
        ax1.set_ylabel('频率分量', fontsize=10)
        ax1.set_title('认知频率谱随时间变化', fontsize=12, fontweight='bold')
        cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
        cbar.set_label('强度', fontsize=8)

        if preset and preset.frequency_spectrum is not None:
            ps = np.asarray(preset.frequency_spectrum, dtype=np.float32).flatten()[:16]
            if len(ps) < 16:
                ps = np.pad(ps, (0, 16 - len(ps)))
            mean_actual = data.mean(axis=1)
            ax2.bar(np.arange(16) - 0.15, ps, width=0.3, color='#2196F3',
                     alpha=0.7, label='预设')
            ax2.bar(np.arange(16) + 0.15, mean_actual, width=0.3,
                     color='#FF5722', alpha=0.7, label='实际(均值)')
            ax2.legend(fontsize=8)
        else:
            energies = [s.energy for s in recent]
            attentions = [s.attention for s in recent]
            entropies = [s.entropy for s in recent]
            ax2.plot(energies, label='能量', color='#4CAF50', linewidth=1.5)
            ax2.plot(attentions, label='注意力', color='#FF9800', linewidth=1.5)
            ax2.plot(entropies, label='熵', color='#9C27B0', linewidth=1.5)
            ax2.legend(fontsize=8, ncol=3)
            ax2.set_ylim(0, 1)

        ax2.set_xlabel('时间步', fontsize=9)
        ax2.set_ylabel('值', fontsize=9)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=120, bbox_inches='tight')
            plt.close(fig)
            return save_path
        plt.close(fig)
        return None

    def render_pca_trajectory(self, history: List[CognitiveWaveState],
                                preset: CognitiveWaveState,
                                save_path: str = "") -> Optional[str]:
        if not HAS_MPL or len(history) < 4:
            return None

        n = min(len(history), 100)
        recent = history[-n:]

        vectors = np.array([s.to_vector() for s in recent])

        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=self.PCA_COMPONENTS)
            projected = pca.fit_transform(vectors)
            pca_obj = pca
        except ImportError as e:
            logger.debug("render_pca_trajectory 执行失败: %s", e)
            pca_obj = None
            mean = vectors.mean(axis=0)
            centered = vectors - mean
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            projected = (centered @ vt[:3].T)

        preset_vec = preset.to_vector().reshape(1, -1)
        if pca_obj is not None:
            preset_proj = pca_obj.transform(preset_vec)[0]
        else:
            preset_proj = (preset_vec - mean) @ vt[:3].T
            preset_proj = preset_proj.flatten()

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        colors = plt.cm.viridis(np.linspace(0.1, 1.0, len(projected)))
        for i in range(1, len(projected)):
            ax.plot(projected[i-1:i+1, 0], projected[i-1:i+1, 1],
                     projected[i-1:i+1, 2], color=colors[i], linewidth=1.5, alpha=0.7)

        ax.scatter(*projected[-1], s=80, color='#FF5722', edgecolors='black',
                    linewidth=1.5, label='当前状态', zorder=5)
        ax.scatter(*preset_proj, s=200, color='#2196F3', marker='*',
                    edgecolors='black', linewidth=2,
                    label=f'预设 ({preset.object_label})', zorder=10)

        ax.set_xlabel('PC1', fontsize=9)
        ax.set_ylabel('PC2', fontsize=9)
        ax.set_zlabel('PC3', fontsize=9)
        ax.set_title(f'3D 认知状态空间轨迹 (n={n})', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.2)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=120, bbox_inches='tight')
            plt.close(fig)
            return save_path
        plt.close(fig)
        return None

    def render_dashboard(self,
                          preset: CognitiveWaveState,
                          actual: CognitiveWaveState,
                          diff: WaveDiffResult,
                          output_dir: str = None,
                          prefix: str = "wave_diff",
                          ) -> Dict[str, str]:
        if output_dir is None:
            output_dir = str(DATA_ROOT / "charts")
        os.makedirs(output_dir, exist_ok=True)
        paths = {}

        radar_path = os.path.join(output_dir, f"{prefix}_radar.png")
        paths["radar"] = self.render_radar(
            preset, actual, title=f"{preset.object_label} 预设vs实际", save_path=radar_path) or ""

        heatmap_path = os.path.join(output_dir, f"{prefix}_heatmap.png")
        paths["heatmap"] = self.render_heatmap(
            self._history, preset=preset, save_path=heatmap_path) or ""

        if len(self._history) >= 4:
            traj_path = os.path.join(output_dir, f"{prefix}_trajectory.png")
            paths["trajectory"] = self.render_pca_trajectory(
                self._history, preset, save_path=traj_path) or ""

        return paths

    def render_diff_report_html(self,
                                  preset: CognitiveWaveState,
                                  actual: CognitiveWaveState,
                                  diff: WaveDiffResult,
                                  save_path: str = None,
                                  ) -> str:
        import time
        if save_path is None:
            save_path = str(DATA_ROOT / "charts" / "wave_diff_report.html")
        radar_path = os.path.join(
            os.path.dirname(save_path) or str(DATA_ROOT / "charts"),
            f"{os.path.splitext(os.path.basename(save_path))[0]}_radar.png")
        radar_saved = self.render_radar(preset, actual, save_path=radar_path)

        heatmap_path = radar_path.replace("_radar", "_heatmap")
        self.render_heatmap(self._history, preset=preset, save_path=heatmap_path)

        status_color = {
            "normal": "#4CAF50", "mild": "#FF9800",
            "moderate": "#F44336", "severe": "#B71C1C"}

        html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>波值差异分析报告</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#0d1117;color:#c9d1d9;padding:20px;max-width:1200px;margin:0 auto}}
h1{{color:#58a6ff;border-bottom:2px solid #30363d;padding-bottom:10px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:20px;margin:15px 0}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:15px}}
.metric{{display:inline-block;margin:5px 15px 5px 0}}
.metric-label{{font-size:12px;color:#8b949e}}
.metric-value{{font-size:20px;font-weight:bold}}
.metric-unit{{font-size:12px;color:#8b949e}}
.status-badge{{display:inline-block;padding:4px 12px;border-radius:12px;font-weight:bold;font-size:13px}}
.diagnosis{{background:#1a2332;border-left:4px solid #58a6ff;padding:12px 16px;border-radius:4px;margin:10px 0}}
.flag{{background:#3d1e1e;color:#ff8a80;padding:3px 8px;border-radius:4px;font-size:12px;margin:2px;display:inline-block}}
img{{max-width:100%;border-radius:4px;border:1px solid #30363d}}
</style>
</head>
<body>
<h1>波值差异分析报告</h1>
<div class="card">
<h3>基本信息</h3>
<p>物体标签: <strong>{preset.object_label}</strong> | 时间: {time.strftime('%H:%M:%S', time.localtime(diff.timestamp))}</p>
<p>状态: <span class="status-badge" style="background:{status_color.get(diff.status,'#666')}">{diff.status.upper()}</span></p>
</div>

<div class="card">
<h3>差异量化指标</h3>
<div class="grid2">
<div>
<div class="metric"><span class="metric-label">欧氏距离</span><br>
<span class="metric-value" style="color:{'#4CAF50' if diff.euclidean_distance<0.5 else '#FF9800' if diff.euclidean_distance<1.5 else '#F44336'}">{diff.euclidean_distance:.4f}</span></div>
<div class="metric"><span class="metric-label">余弦相似度</span><br>
<span class="metric-value" style="color:{'#4CAF50' if diff.cosine_similarity>0.8 else '#FF9800' if diff.cosine_similarity>0.5 else '#F44336'}">{diff.cosine_similarity:.4f}</span></div>
<div class="metric"><span class="metric-label">综合偏离度</span><br>
<span class="metric-value" style="color:{status_color.get(diff.status,'#666')}">{diff.overall_deviation:.4f}</span></div>
</div>
<div>
<div class="metric"><span class="metric-label">能量偏移</span><br>
<span class="metric-value">{diff.energy_drift:+.4f}</span></div>
<div class="metric"><span class="metric-label">熵偏移</span><br>
<span class="metric-value">{diff.entropy_drift:+.4f}</span></div>
<div class="metric"><span class="metric-label">频率重心偏移</span><br>
<span class="metric-value">{diff.frequency_shift:.4f}</span></div>
</div>
</div>
</div>

<div class="card">
<h3>诊断</h3>
<div class="diagnosis">
<strong>根因: {diff.diagnosed_cause}</strong><br>
<em>{diff.suggestion}</em>
</div>
<h4>异常标记:</h4>
{"".join(f'<span class="flag">⚡ {f}</span>' for f in diff.anomaly_flags) if diff.anomaly_flags else '<span style="color:#4CAF50">✅ 无异常</span>'}
</div>

<div class="card">
<h3>可视化</h3>
<h4>雷达图 — 6维对比</h4>
<img src="{os.path.basename(radar_saved) if radar_saved else ''}" alt="雷达图" onerror="this.style.display='none'">
<h4>时频热图 + 状态曲线</h4>
<img src="{os.path.basename(heatmap_path)}" alt="时频热图" onerror="this.style.display='none'">
</div>

<div class="card">
<h3>6维对比明细</h3>
<table style="width:100%;border-collapse:collapse">
<tr style="border-bottom:1px solid #30363d">
<th>维度</th><th>预设</th><th>实际</th><th>差异</th>
</tr>
<tr><td>能量</td><td>{preset.energy:.3f}</td><td>{actual.energy:.3f}</td><td style="color:{'#4CAF50' if abs(diff.energy_drift)<0.2 else '#F44336'}">{diff.energy_drift:+.3f}</td></tr>
<tr><td>熵</td><td>{preset.entropy:.3f}</td><td>{actual.entropy:.3f}</td><td style="color:{'#4CAF50' if abs(diff.entropy_drift)<0.2 else '#F44336'}">{diff.entropy_drift:+.3f}</td></tr>
<tr><td>注意力</td><td>{preset.attention:.3f}</td><td>{actual.attention:.3f}</td><td style="color:{'#4CAF50' if abs(diff.attention_drift)<0.2 else '#F44336'}">{diff.attention_drift:+.3f}</td></tr>
<tr><td>主频X</td><td>{preset.dominant_freq_x:.3f}</td><td>{actual.dominant_freq_x:.3f}</td><td>{actual.dominant_freq_x-preset.dominant_freq_x:+.3f}</td></tr>
<tr><td>主频Y</td><td>{preset.dominant_freq_y:.3f}</td><td>{actual.dominant_freq_y:.3f}</td><td>{actual.dominant_freq_y-preset.dominant_freq_y:+.3f}</td></tr>
<tr><td>波强×相干</td><td>{preset.fluctuation_amplitude*preset.coherence:.3f}</td><td>{actual.fluctuation_amplitude*actual.coherence:.3f}</td><td>{diff.amplitude_drift:+.3f}</td></tr>
</table>
</div>

<p style="text-align:center;color:#8b949e;font-size:11px;margin-top:30px">
天道系统 — 认知波值差异分析模块 | {time.strftime('%Y-%m-%d %H:%M')}</p>
</body>
</html>
"""
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(html)
        return save_path


    def render_state_geometry(self, psi, concepts=None, title="意识态矢几何形态",
                               save_path: str = "") -> Optional[str]:
        if not HAS_MPL:
            return None

        if hasattr(psi, 'detach'):
            psi_np = psi.detach().cpu().numpy()
        else:
            psi_np = np.asarray(psi, dtype=np.complex128)

        probs = np.abs(psi_np) ** 2
        phases = np.angle(psi_np)
        real = np.real(psi_np)
        imag = np.imag(psi_np)

        if concepts is None:
            concepts = [f"概念{i+1}" for i in range(len(probs))]
        else:
            concepts = list(concepts)[:len(probs)]

        fig = plt.figure(figsize=(18, 5))

        ax1 = fig.add_subplot(131)
        colors = plt.cm.viridis(probs / probs.max()) if probs.max() > 0 else plt.cm.viridis(np.ones_like(probs) * 0.5)
        bars = ax1.bar(np.arange(len(probs)), probs, color=colors, alpha=0.8)
        ax1.set_title(f"{title} - Born概率分布", fontsize=12, fontweight='bold')
        ax1.set_xlabel('概念基矢', fontsize=10)
        ax1.set_ylabel('概率', fontsize=10)
        ax1.set_ylim(0, probs.max() * 1.1 if probs.max() > 0 else 1.0)
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.get_xticklabels(), fontsize=7)

        ax2 = fig.add_subplot(132, polar=True)
        ax2.scatter(phases, probs, c=probs, cmap='viridis', s=100 * probs / (probs.max() if probs.max() > 0 else 1),
                     alpha=0.8, edgecolors='white', linewidth=1)
        ax2.set_title(f"{title} - 相位螺旋图", fontsize=12, fontweight='bold')
        ax2.set_ylim(0, probs.max() * 1.1 if probs.max() > 0 else 1.0)

        ax3 = fig.add_subplot(133)
        scatter = ax3.scatter(real, imag, c=probs, cmap='viridis',
                               s=100 * probs / (probs.max() if probs.max() > 0 else 1),
                               alpha=0.8, edgecolors='white', linewidth=1)
        ax3.axhline(0, color='gray', alpha=0.3, linestyle='--')
        ax3.axvline(0, color='gray', alpha=0.3, linestyle='--')
        ax3.set_title(f"{title} - 复平面分布", fontsize=12, fontweight='bold')
        ax3.set_xlabel('实部', fontsize=10)
        ax3.set_ylabel('虚部', fontsize=10)
        ax3.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax3, shrink=0.8)
        cbar.set_label('概率', fontsize=8)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=120, bbox_inches='tight')
            plt.close(fig)
            return save_path
        plt.close(fig)
        return None

    def render_concept_geometry(self, concept_data, save_path: str = "") -> Optional[str]:
        if not HAS_MPL:
            return None

        fig = plt.figure(figsize=(12, 6))

        if isinstance(concept_data, dict):
            names = list(concept_data.keys())
            strengths = np.array([concept_data[k].get('born_strength', concept_data[k]) 
                                if isinstance(concept_data[k], dict) else concept_data[k] 
                                for k in names])
        elif isinstance(concept_data, list):
            names = [c.get('name', f"概念{i}") for i, c in enumerate(concept_data)]
            strengths = np.array([c.get('born_strength', 0.5) for c in concept_data])
        else:
            return None

        ax1 = fig.add_subplot(121)
        colors = plt.cm.coolwarm(strengths / strengths.max()) if strengths.max() > 0 else plt.cm.coolwarm(np.ones_like(strengths) * 0.5)
        bars = ax1.barh(names, strengths, color=colors, alpha=0.8)
        ax1.set_title('概念激活强度', fontsize=12, fontweight='bold')
        ax1.set_xlabel('强度', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, strengths.max() * 1.1 if strengths.max() > 0 else 1.0)

        ax2 = fig.add_subplot(122, projection='polar')
        n = len(strengths)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]
        values = np.concatenate([strengths, strengths[:1]])
        ax2.fill(angles, values, alpha=0.3, color='#2196F3')
        ax2.plot(angles, values, 'o-', color='#2196F3', linewidth=2, markersize=6)
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(names, fontsize=8)
        ax2.set_title('概念空间分布', fontsize=12, fontweight='bold')
        ax2.set_ylim(0, strengths.max() * 1.1 if strengths.max() > 0 else 1.0)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=120, bbox_inches='tight')
            plt.close(fig)
            return save_path
        plt.close(fig)
        return None


__all__ = ["WaveDiffVisualizer"]