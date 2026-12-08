#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
波值分析模块 - 分析预设波值与实际波值的差异
"""

import numpy as np
import time
from typing import Dict, Any, List


from common.L3_0_base import BaseModule
from ._types import WaveType, WaveData


class WaveAnalyzer(BaseModule):
    """波值分析器"""

    def __init__(self):
        self.wave_history = []
        self.apple_cognition_model = AppleCognitionModel()

    def analyze_wave_difference(self, preset_wave: WaveData, actual_wave: WaveData) -> Dict[str, float]:
        """分析预设波值与实际波值的差异"""
        # 计算频率差异
        frequency_diff = abs(preset_wave.frequency - actual_wave.frequency)

        # 计算振幅差异
        amplitude_diff = abs(preset_wave.amplitude - actual_wave.amplitude)

        # 计算相位差异(考虑周期性)
        phase_diff = min(abs(preset_wave.phase - actual_wave.phase),
                         2 * np.pi - abs(preset_wave.phase - actual_wave.phase))

        # 计算模式差异(均方误差)
        pattern_diff = np.sqrt(np.mean(
            np.square(np.array(preset_wave.pattern) - np.array(actual_wave.pattern))))

        # 计算总差异
        total_diff = (frequency_diff / 40.0) + (amplitude_diff / 0.7) + \
            (phase_diff / (2 * np.pi)) + (pattern_diff / 2.0)
        total_diff = min(1.0, total_diff)

        return {
            'frequency_diff': frequency_diff,
            'amplitude_diff': amplitude_diff,
            'phase_diff': phase_diff,
            'pattern_diff': pattern_diff,
            'total_diff': total_diff,
            'similarity': 1.0 - total_diff
        }

    def calculate_average_wave(self, wave_data_list: List[WaveData]) -> WaveData:
        """计算平均波值"""

        if not wave_data_list:
            raise ValueError("Wave data list cannot be empty")

        # 计算平均频率
        avg_frequency = np.mean([wave.frequency for wave in wave_data_list])

        # 计算平均振幅
        avg_amplitude = np.mean([wave.amplitude for wave in wave_data_list])

        # 计算平均相位(考虑周期性)
        phases = [wave.phase for wave in wave_data_list]
        avg_phase = self._average_phase(phases)

        # 计算平均模式
        patterns = np.array([wave.pattern for wave in wave_data_list])
        avg_pattern = list(np.mean(patterns, axis=0))

        # 提取苹果特征
        apple_features = self._extract_apple_features(wave_data_list)

        return WaveData(
            frequency=avg_frequency,
            amplitude=avg_amplitude,
            phase=avg_phase,
            pattern=avg_pattern,
            wave_type=WaveType.AVERAGE,
            apple_features=apple_features
        )

    def _average_phase(self, phases: List[float]) -> float:
        """计算平均相位(考虑周期性)"""
        # 使用复数表示相位,计算平均值
        complex_phases = np.exp(1j * np.array(phases))
        avg_complex = np.mean(complex_phases)
        avg_phase = np.angle(avg_complex)
        if avg_phase < 0:
            avg_phase += 2 * np.pi
        return avg_phase

    def _extract_apple_features(self, wave_data_list: List[WaveData]) -> Dict[str, Any]:
        """提取苹果特征"""
        features = {
            'color': [],
            'shape': [],
            'texture': [],
            'size': [],
            'confidence': []
        }

        for wave in wave_data_list:
            if wave.apple_features:
                for key, value in wave.apple_features.items():
                    if key in features:
                        features[key].append(value)

        # 计算特征平均值
        avg_features = {}
        for key, values in features.items():
            if values:
                if key in ['size', 'confidence']:
                    avg_features[key] = np.mean(values)
                else:  # 对于分类特征,使用众数
                    from collections import Counter
                    counter = Counter(values)
                    avg_features[key] = counter.most_common(1)[0][0]

        return avg_features

    def analyze_apple_cognition(self, wave_data_list: List[WaveData]) -> Dict[str, Any]:
        """分析苹果认知"""
        # 计算平均波值
        avg_wave = self.calculate_average_wave(wave_data_list)

        # 使用苹果认知模型计算认知结果
        cognition_result = self.apple_cognition_model.cognize(avg_wave)

        return {
            'average_wave': avg_wave,
            'cognition_result': cognition_result,
            'analysis_timestamp': time.time()
        }

    def add_wave_data(self, wave_data: WaveData):
        """添加波值数据"""
        self.wave_history.append(wave_data)

    def get_wave_history(self) -> List[WaveData]:
        """获取波值历史"""
        return self.wave_history

    def get_apple_wave_data(self) -> List[WaveData]:
        """获取苹果相关的波值数据"""
        return [wave for wave in self.wave_history if wave.apple_features]


class AppleCognitionModel(BaseModule):
    """苹果物体认知模型"""

    def __init__(self):
        # 苹果认知的基准波值
        self.base_apple_wave = WaveData(
            frequency=55.0,  # 苹果的典型频率
            amplitude=0.75,   # 苹果的典型振幅
            phase=0.0,       # 参考相位
            pattern=self._generate_base_pattern(),
            wave_type=WaveType.PRESET
        )

        # 颜色对应的频率偏移
        self.color_frequency_offset = {
            'red': 5.0,
            'green': -3.0,
            'yellow': 2.0,
            'reddish': 3.0,
            'greenish': -1.0
        }

        # 形状对应的振幅调整
        self.shape_amplitude_factor = {
            'round': 1.0,
            'irregular': 0.8,
            'oval': 0.9
        }

        # 纹理对应的相位调整
        self.texture_phase_offset = {
            'smooth': 0.0,
            'rough': np.pi/4,
            'bumpy': np.pi/2
        }

    def _generate_base_pattern(self) -> List[float]:
        """生成基准波形模式"""
        pattern = []
        for i in range(100):
            t = i / 100.0
            value = 0.75 * np.sin(2 * np.pi * 55.0 * t)
            pattern.append(float(value))
        return pattern

    def cognize(self, wave_data: WaveData) -> Dict[str, Any]:
        """认知苹果"""
        # 计算与基准波值的差异
        analyzer = WaveAnalyzer()
        difference = analyzer.analyze_wave_difference(
            self.base_apple_wave, wave_data)

        # 提取苹果特征
        apple_features = wave_data.apple_features

        # 计算认知置信度
        confidence = difference['similarity']

        # 基于特征调整置信度
        if apple_features:
            # 颜色调整
            color = apple_features.get('color', 'unknown')
            if color in self.color_frequency_offset:
                confidence *= 1.1

            # 形状调整
            shape = apple_features.get('shape', 'unknown')
            if shape == 'round':
                confidence *= 1.1

            # 纹理调整
            texture = apple_features.get('texture', 'unknown')
            if texture == 'smooth':
                confidence *= 1.05

        confidence = min(1.0, confidence)

        # 确定认知结果
        if confidence > 0.8:
            cognition = 'apple'
            certainty = 'high'
        elif confidence > 0.6:
            cognition = 'apple'
            certainty = 'medium'
        elif confidence > 0.4:
            cognition = 'unknown'
            certainty = 'low'
        else:
            cognition = 'unknown'
            certainty = 'very_low'

        return {
            'cognition': cognition,
            'confidence': confidence,
            'certainty': certainty,
            'features': apple_features,
            'wave_difference': difference
        }

    def get_base_apple_wave(self) -> WaveData:
        """获取基准苹果波值"""
        return self.base_apple_wave


def create_wave_analyzer() -> WaveAnalyzer:
    """创建波值分析器"""
    return WaveAnalyzer()


if __name__ == "__main__":
    # 测试波值分析器
    analyzer = create_wave_analyzer()

    # 创建测试数据
    preset_wave = WaveData(
        frequency=55.0,
        amplitude=0.75,
        phase=0.0,
        pattern=[0.0] * 100,
        wave_type=WaveType.PRESET
    )

    actual_wave = WaveData(
        frequency=57.0,
        amplitude=0.72,
        phase=0.1,
        pattern=[0.01] * 100,
        wave_type=WaveType.ACTUAL,
        apple_features={'color': 'red', 'shape': 'round',
                        'texture': 'smooth', 'size': 800, 'confidence': 0.9}
    )

    # 分析差异
    difference = analyzer.analyze_wave_difference(preset_wave, actual_wave)
    print("波值差异分析:")
    print(f"频率差异: {difference['frequency_diff']:.2f} Hz")
    print(f"振幅差异: {difference['amplitude_diff']:.2f}")
    print(f"相位差异: {difference['phase_diff']:.2f} rad")
    print(f"模式差异: {difference['pattern_diff']:.2f}")
    print(f"总差异: {difference['total_diff']:.2f}")
    print(f"相似度: {difference['similarity']:.2f}")

    # 测试苹果认知
    analyzer.add_wave_data(actual_wave)
    apple_analysis = analyzer.analyze_apple_cognition([actual_wave])
    print("\n苹果认知分析:")
    print(f"认知结果: {apple_analysis['cognition_result']['cognition']}")
    print(f"置信度: {apple_analysis['cognition_result']['confidence']:.2f}")
    print(f"确定性: {apple_analysis['cognition_result']['certainty']}")
    print(f"特征: {apple_analysis['cognition_result']['features']}")
