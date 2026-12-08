#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
波值可视化模块 - 动态展示预设波值与实际波值的对比
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import Dict, Any, List
from .analyzer import WaveData, WaveType, WaveAnalyzer
import time


from common.L3_0_base import BaseModule
class WaveVisualizer(BaseModule):
    """波值可视化器"""

    def __init__(self):
        self.analyzer = WaveAnalyzer()
        self.preset_wave = None
        self.actual_waves = []
        self.average_wave = None
        self.fig = None
        self.ax = None
        self.lines = {}
        self.animation = None

    def set_preset_wave(self, wave: WaveData):
        """设置预设波值"""
        self.preset_wave = wave

    def add_actual_wave(self, wave: WaveData):
        """添加实际波值"""
        self.actual_waves.append(wave)
        self.analyzer.add_wave_data(wave)

        # 重新计算平均波值
        if self.actual_waves:
            self.average_wave = self.analyzer.calculate_average_wave(
                self.actual_waves)

    def analyze_wave_differences(self) -> List[Dict[str, float]]:
        """分析所有实际波值与预设波值的差异"""

        if not self.preset_wave:
            return []

        differences = []
        for wave in self.actual_waves:
            diff = self.analyzer.analyze_wave_difference(
                self.preset_wave, wave)
            differences.append(diff)

        return differences

    def calculate_statistics(self) -> Dict[str, Any]:
        """计算波值统计信息"""

        if not self.actual_waves:
            return {}

        differences = self.analyze_wave_differences()

        # 计算差异统计
        frequency_diffs = [d['frequency_diff'] for d in differences]
        amplitude_diffs = [d['amplitude_diff'] for d in differences]
        phase_diffs = [d['phase_diff'] for d in differences]
        pattern_diffs = [d['pattern_diff'] for d in differences]
        total_diffs = [d['total_diff'] for d in differences]
        similarities = [d['similarity'] for d in differences]

        return {
            'sample_count': len(self.actual_waves),
            'frequency_diff': {
                'mean': np.mean(frequency_diffs),
                'std': np.std(frequency_diffs),
                'min': np.min(frequency_diffs),
                'max': np.max(frequency_diffs)
            },
            'amplitude_diff': {
                'mean': np.mean(amplitude_diffs),
                'std': np.std(amplitude_diffs),
                'min': np.min(amplitude_diffs),
                'max': np.max(amplitude_diffs)
            },
            'phase_diff': {
                'mean': np.mean(phase_diffs),
                'std': np.std(phase_diffs),
                'min': np.min(phase_diffs),
                'max': np.max(phase_diffs)
            },
            'pattern_diff': {
                'mean': np.mean(pattern_diffs),
                'std': np.std(pattern_diffs),
                'min': np.min(pattern_diffs),
                'max': np.max(pattern_diffs)
            },
            'total_diff': {
                'mean': np.mean(total_diffs),
                'std': np.std(total_diffs),
                'min': np.min(total_diffs),
                'max': np.max(total_diffs)
            },
            'similarity': {
                'mean': np.mean(similarities),
                'std': np.std(similarities),
                'min': np.min(similarities),
                'max': np.max(similarities)
            }
        }

    def plot_wave_comparison(self):
        """绘制波值对比图"""

        if not self.preset_wave:
            raise ValueError("Preset wave not set")

        # 创建图形
        self.fig, self.ax = plt.subplots(2, 1, figsize=(12, 10))

        # 时间轴
        t = np.linspace(0, 1, len(self.preset_wave.pattern))

        # 绘制预设波值
        self.lines['preset'], = self.ax[0].plot(
            t, self.preset_wave.pattern, 'b-', label='Preset Wave')

        # 绘制实际波值
        if self.actual_waves:
            for i, wave in enumerate(self.actual_waves):
                color = plt.cm.jet(i / len(self.actual_waves))
                line, = self.ax[0].plot(
                    t, wave.pattern, '-', color=color, label=f'Actual Wave {i+1}')
                self.lines[f'actual_{i}'] = line

        # 绘制平均波值
        if self.average_wave:
            self.lines['average'], = self.ax[0].plot(
                t, self.average_wave.pattern, 'g--', label='Average Wave')

        # 设置第一个子图属性
        self.ax[0].set_title('Wave Pattern Comparison')
        self.ax[0].set_xlabel('Time')
        self.ax[0].set_ylabel('Amplitude')
        self.ax[0].legend()
        self.ax[0].grid(True)

        # 绘制差异分析
        if self.actual_waves:
            differences = self.analyze_wave_differences()
            similarity_scores = [d['similarity'] for d in differences]

            self.ax[1].bar(range(len(similarity_scores)),
                           similarity_scores, color='green', alpha=0.6)
            self.ax[1].axhline(y=np.mean(similarity_scores), color='red',
                               linestyle='--', label=f'Mean: {np.mean(similarity_scores):.2f}')
            self.ax[1].set_title('Similarity Scores')
            self.ax[1].set_xlabel('Sample')
            self.ax[1].set_ylabel('Similarity')
            self.ax[1].set_ylim(0, 1)
            self.ax[1].legend()
            self.ax[1].grid(True)

        plt.tight_layout()
        return self.fig

    def animate_wave_comparison(self, interval=1000):
        """创建动态波值对比动画"""

        if not self.preset_wave:
            raise ValueError("Preset wave not set")

        # 创建图形
        self.fig, self.ax = plt.subplots(2, 1, figsize=(12, 10))

        # 时间轴
        t = np.linspace(0, 1, len(self.preset_wave.pattern))

        # 绘制预设波值
        self.lines['preset'], = self.ax[0].plot(
            t, self.preset_wave.pattern, 'b-', label='Preset Wave')

        # 绘制实际波值(初始为空)
        self.lines['actual'], = self.ax[0].plot(
            [], [], 'r-', label='Actual Wave')

        # 绘制平均波值(初始为空)
        self.lines['average'], = self.ax[0].plot(
            [], [], 'g--', label='Average Wave')

        # 设置第一个子图属性
        self.ax[0].set_title('Real-time Wave Pattern Comparison')
        self.ax[0].set_xlabel('Time')
        self.ax[0].set_ylabel('Amplitude')
        self.ax[0].legend()
        self.ax[0].grid(True)
        self.ax[0].set_xlim(0, 1)
        self.ax[0].set_ylim(-1, 1)

        # 绘制差异分析
        self.lines['similarity'], = self.ax[1].plot(
            [], [], 'o-', color='green')
        self.ax[1].set_title('Real-time Similarity Scores')
        self.ax[1].set_xlabel('Sample')
        self.ax[1].set_ylabel('Similarity')
        self.ax[1].set_ylim(0, 1)
        self.ax[1].grid(True)

        plt.tight_layout()

        # 动画更新函数
        def update(frame):
            if frame < len(self.actual_waves):
                wave = self.actual_waves[frame]

                # 更新实际波值
                self.lines['actual'].set_data(t, wave.pattern)

                # 更新平均波值
                if frame > 0:
                    avg_wave = self.analyzer.calculate_average_wave(
                        self.actual_waves[:frame+1])
                    self.lines['average'].set_data(t, avg_wave.pattern)

                # 更新相似度分数
                similarity_scores = []
                for i in range(frame + 1):
                    diff = self.analyzer.analyze_wave_difference(
                        self.preset_wave, self.actual_waves[i])
                    similarity_scores.append(diff['similarity'])
                self.lines['similarity'].set_data(
                    range(len(similarity_scores)), similarity_scores)

                # 调整x轴范围
                if similarity_scores:
                    self.ax[1].set_xlim(0, len(similarity_scores) - 1)

            return list(self.lines.values())

        # 创建动画
        self.animation = animation.FuncAnimation(
            self.fig, update, frames=len(self.actual_waves),
            interval=interval, blit=True
        )

        return self.animation

    def save_visualization(self, filename='wave_visualization.png'):
        """保存可视化结果"""

        if not self.fig:
            self.plot_wave_comparison()
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {filename}")

    def save_animation(self, filename='wave_animation.mp4', fps=1):
        """保存动画"""

        if not self.animation:
            self.animate_wave_comparison()

        writer = animation.FFMpegWriter(fps=fps, metadata=dict(
            artist='Tiandao System'), bitrate=1800)
        self.animation.save(filename, writer=writer)
        print(f"Animation saved to {filename}")

    def get_apple_cognition_analysis(self) -> Dict[str, Any]:
        """获取苹果认知分析"""
        apple_waves = self.analyzer.get_apple_wave_data()
        if not apple_waves:
            return {}

        analysis = self.analyzer.analyze_apple_cognition(apple_waves)
        return analysis


def create_wave_visualizer() -> WaveVisualizer:
    """创建波值可视化器"""
    return WaveVisualizer()


if __name__ == "__main__":
    # 测试波值可视化器
    visualizer = create_wave_visualizer()

    # 创建预设波值
    preset_wave = WaveData(
        frequency=55.0,
        amplitude=0.75,
        phase=0.0,
        pattern=[0.75 * np.sin(2 * np.pi * 55.0 * t/100) for t in range(100)],
        wave_type=WaveType.PRESET
    )
    visualizer.set_preset_wave(preset_wave)

    # 创建多个实际波值
    for i in range(5):
        # 模拟不同的苹果特征
        colors = ['red', 'green', 'yellow', 'reddish', 'greenish']
        shapes = ['round', 'oval', 'round', 'irregular', 'round']
        textures = ['smooth', 'smooth', 'rough', 'smooth', 'bumpy']

        # 生成带有噪声的实际波值
        noise = np.random.normal(0, 0.05, 100)
        actual_pattern = [
            0.75 * np.sin(2 * np.pi * (55.0 + i) * t/100) + noise[t] for t in range(100)]

        actual_wave = WaveData(
            frequency=55.0 + i,
            amplitude=0.75 + np.random.uniform(-0.05, 0.05),
            phase=np.random.uniform(0, 2*np.pi),
            pattern=actual_pattern,
            wave_type=WaveType.ACTUAL,
            apple_features={
                'color': colors[i],
                'shape': shapes[i],
                'texture': textures[i],
                'size': 800 + i * 50,
                'confidence': 0.9 - i * 0.05
            }
        )
        visualizer.add_actual_wave(actual_wave)
        time.sleep(0.5)

    # 分析波值差异
    statistics = visualizer.calculate_statistics()
    print("波值统计信息:")
    print(f"样本数量: {statistics['sample_count']}")
    print(
        f"平均相似度: {statistics['similarity']['mean']:.2f} ± {statistics['similarity']['std']:.2f}")

    # 绘制波值对比
    fig = visualizer.plot_wave_comparison()
    visualizer.save_visualization('wave_comparison.png')

    # 创建动画
    anim = visualizer.animate_wave_comparison()
    visualizer.save_animation('wave_animation.mp4')

    # 分析苹果认知
    apple_analysis = visualizer.get_apple_cognition_analysis()
    print("\n苹果认知分析:")
    if apple_analysis:
        print(f"认知结果: {apple_analysis['cognition_result']['cognition']}")
        print(f"置信度: {apple_analysis['cognition_result']['confidence']:.2f}")
        print(f"确定性: {apple_analysis['cognition_result']['certainty']}")
        print(f"特征: {apple_analysis['cognition_result']['features']}")

    plt.show()
