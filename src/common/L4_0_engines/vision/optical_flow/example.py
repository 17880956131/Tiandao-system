# -*- coding: utf-8 -*-
"""光流模块使用示例"""

import numpy as np
from common.L4_0_engines.vision.optical_flow.unified import (
    create_unified_optical_flow,
    create_optical_flow_config
)
from common.L4_0_engines.vision.config_loader import get_optical_flow_config


def main():
    """示例:使用统一光流模块"""
    # 1. 从配置文件加载配置
    print("=== 从配置文件加载配置 ===")
    config_dict = get_optical_flow_config(mode="fast_monitoring")
    print(f"配置: {config_dict}")

    # 2. 创建光流配置
    print("\n=== 创建光流配置 ===")
    config = create_optical_flow_config(
        algorithm=config_dict['algorithm'],
        representation=config_dict['representation'],
        preferred_device=config_dict['preferred_device'],
        fallback_devices=config_dict['fallback_devices']
    )
    print(f"配置对象: {config}")

    # 3. 创建统一光流计算器
    print("\n=== 创建统一光流计算器 ===")
    optical_flow = create_unified_optical_flow(config)
    print(f"光流计算器状态: {optical_flow.get_status()}")

    # 4. 加载测试图像
    print("\n=== 加载测试图像 ===")
    # 这里使用随机生成的图像作为示例
    frame1 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    frame2 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"图像形状: {frame1.shape}")

    # 5. 计算光流
    print("\n=== 计算光流 ===")
    result = optical_flow.compute(frame1, frame2)
    print(f"光流计算结果: {result.keys()}")

    # 6. 打印结果形状
    for key, value in result.items():
        print(f"{key} 形状: {value.shape}")

    # 7. 测试不同模式
    print("\n=== 测试不同模式 ===")

    # 精密操控模式
    precision_config = create_optical_flow_config(
        algorithm="raft",
        representation="vector",
        preferred_device="gpu"
    )
    precision_flow = create_unified_optical_flow(precision_config)
    precision_result = precision_flow.compute(frame1, frame2)
    print(f"精密操控模式结果: {precision_result.keys()}")

    # 轻量模式
    lightweight_config = create_optical_flow_config(
        algorithm="lk",
        representation="scalar",
        preferred_device="cpu"
    )
    lightweight_flow = create_unified_optical_flow(lightweight_config)
    lightweight_result = lightweight_flow.compute(frame1, frame2)
    print(f"轻量模式结果: {lightweight_result.keys()}")

    print("\n=== 示例完成 ===")


if __name__ == "__main__":
    main()
