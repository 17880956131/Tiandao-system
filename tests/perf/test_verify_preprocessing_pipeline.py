# -*- coding: utf-8 -*-
"""
预处理管道验证
==============
"""
import os
import sys
import time
import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def test_standardized_frame():
    """测试 StandardizedFrame 标准化格式"""
    print("\n" + "=" * 60)
    print("测试 1: StandardizedFrame 标准化")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.preprocessing import StandardizedFrame

    # 测试摄像头帧
    raw_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    frame = StandardizedFrame.from_camera(raw_image)
    print(f"  摄像头帧: shape={tuple(frame.data.shape)}, dtype={frame.data.dtype}")
    assert frame.data.shape == (3, 64, 64), "摄像头帧形状错误"
    assert frame.data.dtype == torch.float32, "摄像头帧类型错误"
    assert frame.data.min() >= 0 and frame.data.max() <= 1, "摄像头帧范围错误"
    print("  ✓ 摄像头帧标准化通过")

    # 测试音频帧
    raw_audio = np.random.randn(16000).astype(np.float32)
    frame = StandardizedFrame.from_audio(raw_audio)
    print(f"  音频帧: shape={tuple(frame.data.shape)}, dtype={frame.data.dtype}")
    assert frame.data.dim() == 2, "音频帧维度错误"
    assert frame.data.dtype == torch.float32, "音频帧类型错误"
    print("  ✓ 音频帧标准化通过")

    # 测试触觉帧
    raw_touch = np.random.randn(64).astype(np.float32)
    frame = StandardizedFrame.from_touch(raw_touch)
    print(f"  触觉帧: shape={tuple(frame.data.shape)}, dtype={frame.data.dtype}")
    assert frame.data.dim() == 2, "触觉帧维度错误"
    assert frame.data.dtype == torch.float32, "触觉帧类型错误"
    print("  ✓ 触觉帧标准化通过")


def test_quality_checker():
    """测试 QualityChecker 质量检查"""
    print("\n" + "=" * 60)
    print("测试 2: QualityChecker 质量检查")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.preprocessing import StandardizedFrame, QualityChecker

    checker = QualityChecker()

    # 正常帧（使用均匀数据避免噪声检测误报）
    normal_image = np.full((3, 64, 64), 0.5, dtype=np.float32)
    frame = StandardizedFrame.from_camera(normal_image)
    result = checker.check_frame(frame)
    print(f"  正常帧: quality={result['overall_quality']}, issues={result['issues']}")
    assert result["overall_quality"] >= 0.8, "正常帧质量分数过低"
    print("  ✓ 正常帧检查通过")

    # 异常帧（全零）
    zero_image = np.zeros((3, 64, 64), dtype=np.float32)
    frame = StandardizedFrame.from_camera(zero_image)
    result = checker.check_frame(frame)
    print(f"  全零帧: quality={result['overall_quality']}, issues={result['issues']}")
    assert len(result["issues"]) > 0, "全零帧应检测到问题"
    print("  ✓ 异常帧检测通过")

    # 健康状态
    health = checker.get_sensor_health("camera")
    print(f"  健康状态: {health}")
    assert "status" in health, "健康状态格式错误"
    print("  ✓ 健康状态检查通过")


def test_time_aligner():
    """测试 MultiSensorTimeAligner 时间对齐"""
    print("\n" + "=" * 60)
    print("测试 3: MultiSensorTimeAligner 时间对齐")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.preprocessing import StandardizedFrame, MultiSensorTimeAligner

    aligner = MultiSensorTimeAligner(window_size_ms=50)

    # 添加多传感器帧
    t0 = int(time.time_ns())
    for i in range(5):
        cam_frame = StandardizedFrame.from_camera(
            np.random.rand(3, 64, 64).astype(np.float32),
            timestamp_ns=t0 + i * 33_000_000,
        )
        audio_frame = StandardizedFrame.from_audio(
            np.random.randn(1600).astype(np.float32),
            timestamp_ns=t0 + i * 33_000_000 + 5_000_000,
        )
        aligner.add_frame(cam_frame)
        aligner.add_frame(audio_frame)

    aligned = aligner.get_aligned_frames()
    print(f"  对齐帧: {list(aligned.keys())}")
    assert "camera" in aligned, "摄像头帧应在对齐结果中"
    assert "audio" in aligned, "音频帧应在对齐结果中"
    print("  ✓ 时间对齐通过")

    sync_quality = aligner.get_sync_quality()
    print(f"  同步质量: {sync_quality}")
    assert all(v >= 0 for v in sync_quality.values()), "同步质量应非负"
    print("  ✓ 同步质量评估通过")


def test_feature_extractor():
    """测试 FeatureExtractor 特征提取"""
    print("\n" + "=" * 60)
    print("测试 4: FeatureExtractor 特征提取")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.preprocessing import StandardizedFrame, FeatureExtractor

    extractor = FeatureExtractor()

    # 图像特征
    image = np.random.rand(3, 64, 64).astype(np.float32)
    frame = StandardizedFrame.from_camera(image)
    features = extractor.extract(frame)
    print(f"  图像特征: vector_dim={features['feature_vector'].shape[0]}, keys={list(features['features'].keys())}")
    assert features["feature_vector"].shape[0] == 128, "图像特征维度错误"
    print("  ✓ 图像特征提取通过")

    # 音频特征
    audio = np.random.randn(16000).astype(np.float32)
    frame = StandardizedFrame.from_audio(audio)
    features = extractor.extract(frame)
    print(f"  音频特征: vector_dim={features['feature_vector'].shape[0]}, keys={list(features['features'].keys())}")
    assert features["feature_vector"].shape[0] == 128, "音频特征维度错误"
    assert "mfcc" in features["features"], "应包含 MFCC 特征"
    print("  ✓ 音频特征提取通过")

    # 触觉特征
    touch = np.random.randn(64).astype(np.float32)
    frame = StandardizedFrame.from_touch(touch)
    features = extractor.extract(frame)
    print(f"  触觉特征: vector_dim={features['feature_vector'].shape[0]}, keys={list(features['features'].keys())}")
    assert features["feature_vector"].shape[0] == 64, "触觉特征维度错误"
    print("  ✓ 触觉特征提取通过")


def test_pipeline():
    """测试 PreprocessingPipeline 完整管道"""
    print("\n" + "=" * 60)
    print("测试 5: PreprocessingPipeline 完整管道")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.preprocessing import PreprocessingPipeline

    pipeline = PreprocessingPipeline()

    # 处理多帧数据
    t0 = int(time.time_ns())
    for i in range(10):
        camera_data = np.random.rand(64, 64, 3).astype(np.float32)
        audio_data = np.random.randn(1600).astype(np.float32)

        pipeline.process(
            camera_data,
            sensor_type="camera",
            timestamp_ns=t0 + i * 33_000_000,
            source="camera/rgb",
        )
        pipeline.process(
            audio_data,
            sensor_type="audio",
            timestamp_ns=t0 + i * 33_000_000 + 2_000_000,
            source="audio/raw",
        )

    stats = pipeline.get_stats()
    print(f"  处理统计: total_frames={stats['total_frames_processed']}, avg_latency={stats['avg_latency_ms']:.2f}ms")
    assert stats["total_frames_processed"] == 20, "处理帧数错误"

    aligned = pipeline.get_aligned_frames()
    print(f"  对齐帧: {list(aligned.keys())}")
    assert "camera" in aligned and "audio" in aligned, "对齐帧不完整"

    health = pipeline.get_all_health()
    print(f"  健康状态: {health}")

    feature_vec = pipeline.get_latest_feature_vector("camera")
    print(f"  图像特征向量: dim={feature_vec.shape[0]}")
    assert feature_vec.shape[0] == 128, "特征向量维度错误"

    print("  ✓ 完整管道测试通过")


def main():
    print("=" * 60)
    print("预处理管道验证")
    print("=" * 60)

    test_standardized_frame()
    test_quality_checker()
    test_time_aligner()
    test_feature_extractor()
    test_pipeline()

    print("\n" + "=" * 60)
    print("预处理管道验证完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
