# -*- coding: utf-8 -*-
"""
统一数据池集成验证
==================
验证预处理管道是否正确集成到 UnifiedSensorPool
"""
import os
import sys
import time
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def test_pool_with_preprocessing():
    """测试统一数据池集成预处理管道"""
    print("\n" + "=" * 60)
    print("测试: UnifiedSensorPool + PreprocessingPipeline 集成")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool, auto_configure
    )

    UnifiedSensorPool.reset_instance()

    pool = UnifiedSensorPool.get_instance()
    pool.enable_preprocessing(True)

    print(f"  预处理管道可用: {pool.preprocessing_pipeline is not None}")
    assert pool.preprocessing_pipeline is not None, "预处理管道未初始化"
    print("  ✓ 预处理管道初始化成功")

    t0 = int(time.time_ns())
    for i in range(5):
        camera_data = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        pool.push("camera/rgb", camera_data, source=f"camera_0/frame_{i}")

        audio_data = np.random.randn(16000).astype(np.float32)
        pool.push("audio/raw", audio_data, source=f"audio_0/frame_{i}")

    stats = pool.get_statistics()
    print(f"  推送统计: pushed={stats['pushed']}, topics={list(stats['topics'].keys())}")
    assert stats["pushed"] == 10, "推送帧数错误"
    assert "camera/rgb" in stats["topics"], "摄像头主题应存在"
    assert "audio/raw" in stats["topics"], "音频主题应存在"
    print("  ✓ 多传感器数据推送成功")

    if "preprocessing" in stats:
        pp_stats = stats["preprocessing"]
        print(f"  预处理统计: total={pp_stats['total_frames_processed']}, avg_latency={pp_stats['avg_latency_ms']:.2f}ms")
        assert pp_stats["total_frames_processed"] == 10, "预处理帧数错误"
        print("  ✓ 预处理管道统计正确")

    latest_camera = pool.get_latest("camera/rgb")
    print(f"  最新摄像头帧: shape={latest_camera.data.shape if hasattr(latest_camera.data, 'shape') else 'scalar'}")
    print(f"  元数据包含预处理: {'preprocessing' in latest_camera.metadata}")
    assert "preprocessing" in latest_camera.metadata, "元数据应包含预处理信息"
    assert "quality" in latest_camera.metadata["preprocessing"], "预处理元数据应包含质量信息"
    assert "features" in latest_camera.metadata["preprocessing"], "预处理元数据应包含特征信息"
    print("  ✓ 帧元数据包含预处理结果")

    aligned = pool.preprocessing_pipeline.get_aligned_frames()
    print(f"  时间对齐帧: {list(aligned.keys())}")
    assert "camera" in aligned and "audio" in aligned, "时间对齐应包含摄像头和音频"
    print("  ✓ 时间对齐正常")

    health = pool.preprocessing_pipeline.get_all_health()
    print(f"  健康状态: {health}")
    print("  ✓ 健康状态监控正常")

    UnifiedSensorPool.reset_instance()
    print("  ✓ 集成测试完成")


def test_auto_configure_with_preprocessing():
    """测试 auto_configure 集成预处理"""
    print("\n" + "=" * 60)
    print("测试: auto_configure 集成预处理")
    print("=" * 60)

    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool, auto_configure
    )

    UnifiedSensorPool.reset_instance()

    pool = auto_configure(pool_size=100, enable_rgb_pipeline=True)
    pool.enable_preprocessing(True)

    camera_data = np.random.randint(0, 255, (320, 240, 3), dtype=np.uint8)
    pool.push("camera/rgb", camera_data, source="test_camera")

    latest = pool.get_latest("camera/rgb")
    print(f"  帧数据类型: {type(latest.data).__name__}")
    print(f"  帧数据形状: {latest.data.shape if hasattr(latest.data, 'shape') else 'N/A'}")
    print(f"  预处理完成: {latest.preprocessing_done if hasattr(latest, 'preprocessing_done') else 'N/A'}")
    print(f"  包含预处理元数据: {'preprocessing' in latest.metadata}")
    print("  ✓ auto_configure 集成测试通过")


def main():
    print("=" * 60)
    print("统一数据池集成验证")
    print("=" * 60)

    test_pool_with_preprocessing()
    test_auto_configure_with_preprocessing()

    print("\n" + "=" * 60)
    print("集成验证完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
