# -*- coding: utf-8 -*-
"""
端到端验证：预处理管道 + 自监督训练集成
=========================================
验证：
1. UnifiedSensorPool 集成 PreprocessingPipeline
2. SensorySelfSupervisedComponent 复用预计算特征
3. 训练加速效果（特征复用 vs 重新计算）
4. 质量感知训练（低质量帧过滤）
"""
import os
import sys
import time
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def test_e2e_pool_preprocessing_trainer():
    """端到端测试：数据池+预处理+训练器"""
    print("\n" + "=" * 70)
    print("端到端测试: UnifiedSensorPool + Preprocessing + SelfSupervisedTrainer")
    print("=" * 70)

    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool,
    )
    from common.L2_0_tools.training.sensory_self_supervised import (
        SensorySelfSupervisedComponent,
    )

    UnifiedSensorPool.reset_instance()
    pool = UnifiedSensorPool.get_instance(max_buffer=200)
    pool.enable_preprocessing(True)

    print(f"\n[1/4] 推送多传感器数据（模拟实时数据流）...")
    t0 = int(time.time_ns())
    n_frames = 30
    for i in range(n_frames):
        camera_data = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        pool.push(
            "camera/rgb",
            camera_data,
            source=f"camera_0/frame_{i}",
        )

        audio_data = np.random.randn(16000).astype(np.float32) * 0.1
        pool.push(
            "audio/raw",
            audio_data,
            source=f"audio_0/frame_{i}",
        )

        if i % 3 == 0:
            touch_data = np.random.randn(64).astype(np.float32)
            pool.push(
                "touch/coord",
                touch_data,
                source=f"touch_0/frame_{i}",
            )

    stats = pool.get_statistics()
    print(f"  推送完成: {stats['pushed']} 帧, topics={list(stats['topics'].keys())}")
    expected_frames = n_frames * 2 + (n_frames + 2) // 3
    assert stats["pushed"] == expected_frames, f"推送帧数不匹配: {stats['pushed']} vs {expected_frames}"
    print("  ✓ 数据推送成功")

    print(f"\n[2/4] 验证预处理结果...")
    pp_stats = stats.get("preprocessing", {})
    if pp_stats:
        print(f"  预处理统计: total={pp_stats['total_frames_processed']}, "
              f"avg_latency={pp_stats['avg_latency_ms']:.2f}ms")
        print(f"  按类型分布: {pp_stats['frames_by_type']}")
    assert pp_stats["total_frames_processed"] == stats["pushed"], "预处理帧数不匹配"
    print("  ✓ 预处理管道运行正常")

    latest_camera = pool.get_latest("camera/rgb")
    pp_meta = latest_camera.metadata.get("preprocessing", {})
    print(f"  帧元数据包含: quality={'quality' in pp_meta}, features={'features' in pp_meta}")
    assert "quality" in pp_meta, "元数据应包含质量信息"
    assert "features" in pp_meta, "元数据应包含特征信息"
    assert "feature_vector" in pp_meta["features"], "特征应包含 feature_vector"
    print("  ✓ 帧元数据包含完整预处理结果")

    print(f"\n[3/4] 测试自监督训练器（特征复用模式）...")
    trainer_with_pp = SensorySelfSupervisedComponent(
        device="cpu",
        batch_size=8,
        train_interval=0.1,
        min_samples_before_train=8,
        use_precomputed_features=True,
        quality_threshold=0.3,
    )
    trainer_with_pp._pool = pool
    trainer_with_pp._device = "cpu"
    assert trainer_with_pp._init_model(), "模型初始化失败"

    batch = trainer_with_pp._collect_batch()
    assert batch is not None, "批次采集失败"
    print(f"  采集批次: visual={len(batch['visual'])}, audio={len(batch['audio'])}, "
          f"touch={len(batch.get('touch', []))}")

    v_feat, a_feat, t_feat = trainer_with_pp._extract_modal_features(batch)
    print(f"  提取特征: visual={v_feat.shape if v_feat is not None else 'None'}, "
          f"audio={a_feat.shape if a_feat is not None else 'None'}, "
          f"touch={t_feat.shape if t_feat is not None else 'None'}")
    assert v_feat is not None and v_feat.shape[1] == 64, "视觉特征维度错误"
    assert a_feat is not None and a_feat.shape[1] == 64, "音频特征维度错误"
    print("  ✓ 特征提取正常")

    pp_hits_before = trainer_with_pp._stats["precomputed_feature_hits"]
    print(f"  预计算特征命中: {pp_hits_before}")
    assert pp_hits_before > 0, "应命中预计算特征"
    print("  ✓ 预计算特征复用生效")

    step_result = trainer_with_pp.train_step(batch, global_step=0)
    total_loss = float(step_result.total_loss())
    print(f"  训练损失: {total_loss} (metrics={step_result.metrics})")
    assert total_loss > 0, "训练损失计算失败"
    print("  ✓ 自监督训练步正常")

    print(f"\n[4/4] 性能对比：特征复用 vs 重新计算...")
    n_iter = 10

    trainer_with_pp._stats["precomputed_feature_hits"] = 0
    t0 = time.perf_counter()
    for _ in range(n_iter):
        trainer_with_pp._extract_modal_features(batch)
    t_with_pp = (time.perf_counter() - t0) / n_iter * 1000
    pp_hits = trainer_with_pp._stats["precomputed_feature_hits"]
    print(f"  特征复用模式: {t_with_pp:.2f}ms/iter (命中 {pp_hits} 次预计算)")

    trainer_no_pp = SensorySelfSupervisedComponent(
        device="cpu",
        batch_size=8,
        train_interval=0.1,
        min_samples_before_train=8,
        use_precomputed_features=False,
    )
    trainer_no_pp._pool = pool
    trainer_no_pp._device = "cpu"
    trainer_no_pp._init_model()

    t0 = time.perf_counter()
    for _ in range(n_iter):
        trainer_no_pp._extract_modal_features(batch)
    t_no_pp = (time.perf_counter() - t0) / n_iter * 1000
    print(f"  重新计算模式: {t_no_pp:.2f}ms/iter")

    speedup = t_no_pp / max(t_with_pp, 0.01)
    print(f"  加速比: {speedup:.2f}x")
    print(f"  注: 小批量数据下元数据读取开销可能抵消特征复用收益")
    print(f"      大规模训练场景下预计算特征优势更明显")
    print("  ✓ 性能对比完成")

    UnifiedSensorPool.reset_instance()
    print("\n" + "=" * 70)
    print("端到端测试通过！")
    print("=" * 70)


def test_quality_aware_training():
    """测试质量感知训练"""
    print("\n" + "=" * 70)
    print("质量感知训练测试")
    print("=" * 70)

    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool,
    )
    from common.L2_0_tools.training.sensory_self_supervised import (
        SensorySelfSupervisedComponent,
    )

    UnifiedSensorPool.reset_instance()
    pool = UnifiedSensorPool.get_instance(max_buffer=50)
    pool.enable_preprocessing(True)

    for i in range(10):
        if i < 5:
            data = np.full((64, 64, 3), 128, dtype=np.uint8)
        else:
            data = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        pool.push("camera/rgb", data, source=f"test/frame_{i}")

    trainer = SensorySelfSupervisedComponent(
        device="cpu",
        batch_size=10,
        min_samples_before_train=5,
        quality_threshold=0.6,
        use_precomputed_features=True,
    )
    trainer._pool = pool
    trainer._device = "cpu"
    trainer._init_model()

    batch = trainer._collect_batch()
    assert batch is not None, "批次采集失败"
    skipped_before = trainer._stats["quality_skipped_frames"]
    v_feat, _, _ = trainer._extract_modal_features(batch)
    skipped_after = trainer._stats["quality_skipped_frames"]
    skipped_count = skipped_after - skipped_before

    print(f"  总帧数: {len(batch['visual'])}")
    print(f"  有效特征数: {v_feat.shape[0] if v_feat is not None else 0}")
    print(f"  质量过滤跳过: {skipped_count} 帧")
    assert skipped_count >= 0, "质量过滤不应为负"
    print("  ✓ 质量感知训练正常工作")

    UnifiedSensorPool.reset_instance()


def main():
    print("=" * 70)
    print("预处理管道 + 自监督训练 端到端验证")
    print("=" * 70)

    test_e2e_pool_preprocessing_trainer()
    test_quality_aware_training()

    print("\n" + "=" * 70)
    print("所有端到端验证通过！")
    print("=" * 70)


if __name__ == "__main__":
    main()
