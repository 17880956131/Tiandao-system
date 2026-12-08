# -*- coding: utf-8 -*-
"""
性能监控器验证
==============
验证：
1. 基本步骤记录和阶段耗时统计
2. 瓶颈检测和排序
3. 优化建议生成
4. 训练卡住检测
5. Context manager 方式记录
"""
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def test_basic_step_recording():
    """测试基本步骤记录"""
    print("\n" + "=" * 60)
    print("测试 1: 基本步骤记录")
    print("=" * 60)

    from common.L2_0_tools.training.train_system.performance_monitor import PerformanceMonitor

    monitor = PerformanceMonitor(window_size=10)

    for i in range(5):
        monitor.start_step(i)
        monitor.start_phase("forward")
        time.sleep(0.01)
        monitor.end_phase()
        monitor.start_phase("backward")
        time.sleep(0.005)
        monitor.end_phase()
        monitor.end_step()

    stats = monitor.get_all_stats()
    print(f"  总步数: {stats['total_profiles']}")
    assert stats['total_profiles'] == 5, "应有 5 条记录"

    fwd_stats = monitor.get_phase_stats("forward")
    print(f"  forward 阶段: avg={fwd_stats['avg_ms']:.1f}ms, count={fwd_stats['count']}")
    assert fwd_stats['count'] == 5, "forward 应有 5 次记录"
    assert fwd_stats['avg_ms'] >= 10, "forward 平均应 >= 10ms"

    bw_stats = monitor.get_phase_stats("backward")
    print(f"  backward 阶段: avg={bw_stats['avg_ms']:.1f}ms, count={bw_stats['count']}")
    assert bw_stats['count'] == 5, "backward 应有 5 次记录"
    print("  ✓ 基本步骤记录测试通过")


def test_bottleneck_detection():
    """测试瓶颈检测"""
    print("\n" + "=" * 60)
    print("测试 2: 瓶颈检测与优化建议")
    print("=" * 60)

    from common.L2_0_tools.training.train_system.performance_monitor import PerformanceMonitor

    monitor = PerformanceMonitor(window_size=10, slow_threshold_ms=50.0)

    for i in range(5):
        monitor.start_step(i)
        monitor.start_phase("data_loading")
        time.sleep(0.002)
        monitor.end_phase()
        monitor.start_phase("forward")
        time.sleep(0.06)  # > 50ms 阈值，触发 slow 检测
        monitor.end_phase()
        monitor.start_phase("loss_compute")
        time.sleep(0.01)
        monitor.end_phase()
        monitor.end_step()

    summary = monitor.get_bottleneck_summary(top_k=3)
    print(f"  状态: {summary['status']}")
    print(f"  总步数: {summary['total_steps']}")
    print(f"  最新步耗时: {summary['latest_total_ms']:.1f}ms")

    assert summary['status'] == 'ok', "状态应为 ok"
    assert len(summary['bottlenecks']) == 3, "应有 3 个瓶颈"

    top = summary['bottlenecks'][0]
    print(f"  主要瓶颈: {top['phase']} ({top['percentage']}%), avg={top['avg_ms']}ms")
    assert top['phase'] == 'forward', "主要瓶颈应为 forward"
    assert top['percentage'] > 10, f"forward 占比应 > 10%, 实际 {top['percentage']}%"

    advice = summary.get('overall_advice')
    print(f"  整体建议: {advice}")
    assert advice is not None, "应有整体建议"
    assert 'forward' in advice, "建议中应提到 forward"
    print("  ✓ 瓶颈检测测试通过")


def test_stuck_detection():
    """测试训练卡住检测"""
    print("\n" + "=" * 60)
    print("测试 3: 训练卡住检测")
    print("=" * 60)

    from common.L2_0_tools.training.train_system.performance_monitor import PerformanceMonitor

    monitor = PerformanceMonitor(window_size=5)

    # 正常步骤
    monitor.start_step(0)
    monitor.start_phase("forward")
    time.sleep(0.01)
    monitor.end_phase()
    monitor.end_step()

    assert not monitor.is_training_stuck(threshold_ms=30000), "正常步骤不应判定为卡住"
    print("  ✓ 正常步骤检测通过")

    # 模拟卡住步骤
    monitor.start_step(1)
    monitor.start_phase("forward")
    time.sleep(0.01)
    monitor.end_phase()
    # 手动篡改 total_time_ms 模拟卡住
    monitor._profiles[-1].total_time_ms = 60000

    assert monitor.is_training_stuck(threshold_ms=30000), "应检测到卡住"
    print("  ✓ 卡住检测测试通过")


def test_context_manager():
    """测试 context manager 方式"""
    print("\n" + "=" * 60)
    print("测试 4: Context Manager 方式")
    print("=" * 60)

    from common.L2_0_tools.training.train_system.performance_monitor import PerformanceMonitor

    monitor = PerformanceMonitor(window_size=5)

    monitor.start_step(0)
    # 沙箱/高负载环境下 time.sleep 实际时长可能偏离标称值（实测 6.5~21ms 波动），
    # 因此先测真实耗时作为断言基线，验证监控器记录值与真实耗时一致即可
    t0 = time.perf_counter()
    with monitor.scope("forward"):
        time.sleep(0.01)
    fwd_real_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    with monitor.scope("backward"):
        time.sleep(0.005)
    bw_real_ms = (time.perf_counter() - t0) * 1000
    monitor.end_step()

    fwd = monitor.get_phase_stats("forward")
    bw = monitor.get_phase_stats("backward")
    print(f"  forward: {fwd['avg_ms']:.1f}ms (实际 {fwd_real_ms:.1f}ms), backward: {bw['avg_ms']:.1f}ms (实际 {bw_real_ms:.1f}ms)")
    assert fwd['avg_ms'] > 0, "forward 应有记录耗时"
    assert bw['avg_ms'] > 0, "backward 应有记录耗时"
    assert fwd['avg_ms'] >= fwd_real_ms * 0.8, "forward 记录值应接近真实耗时"
    assert bw['avg_ms'] >= bw_real_ms * 0.8, "backward 记录值应接近真实耗时"
    print("  ✓ Context Manager 测试通过")


def test_window_size_limit():
    """测试滑动窗口限制"""
    print("\n" + "=" * 60)
    print("测试 5: 滑动窗口限制")
    print("=" * 60)

    from common.L2_0_tools.training.train_system.performance_monitor import PerformanceMonitor

    monitor = PerformanceMonitor(window_size=3)

    for i in range(5):
        monitor.start_step(i)
        monitor.start_phase("forward")
        time.sleep(0.001)
        monitor.end_phase()
        monitor.end_step()

    assert len(monitor._profiles) == 3, "窗口大小应为 3"
    times = monitor.get_step_times()
    assert len(times) == 3, "应只保留最近 3 步"
    assert times[0][0] == 2, "最早一步应为 step 2"
    assert times[-1][0] == 4, "最新一步应为 step 4"
    print("  ✓ 滑动窗口限制测试通过")


def main():
    print("=" * 60)
    print("性能监控器验证")
    print("=" * 60)

    test_basic_step_recording()
    test_bottleneck_detection()
    test_stuck_detection()
    test_context_manager()
    test_window_size_limit()

    print("\n" + "=" * 60)
    print("所有性能监控器验证通过！")
    print("=" * 60)


if __name__ == "__main__":
    main()
