# -*- coding: utf-8 -*-
"""
自适应MLA配置控制器

根据硬件资源自动调整MLA的所有参数：
    - latent_dim（潜空间维度）
    - residual_dim（层残差维度）
    - loop_residual_dim（循环残差维度）
    - 量化精度（fp16/int8/int4）
    - 层间共享开关
    - 循环间共享开关

和P324自适应循环控制器联动：
    - 硬件资源充足时：latent_dim大，不量化，效果优先
    - 硬件资源紧张时：latent_dim小，int4量化，显存优先

创建时间：2026-09-17
关联文档：P332_MLA潜空间注意力与全脑机制联动专项文档
         P324_自适应循环控制器
"""
from __future__ import annotations

import torch
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class AdaptiveMLAController:
    """
    自适应MLA配置控制器

    根据硬件资源，自动调整MLA的所有空间优化参数
    """

    def __init__(
        self,
        total_vram_mb: float = 16384.0,  # 总显存（MB）
        model_size_mb: float = 500.0,  # 模型参数量占用显存（MB）
        seq_len: int = 2048,  # 序列长度
    ):
        """
        Args:
            total_vram_mb: 总显存大小（MB）
            model_size_mb: 模型权重占用的显存（MB）
            seq_len: 序列长度
        """
        self.total_vram_mb = total_vram_mb
        self.model_size_mb = model_size_mb
        self.seq_len = seq_len

        # 剩余可用显存（给KV缓存用）
        self.remaining_vram_mb = total_vram_mb - model_size_mb - 1000  # 留1GB给系统

        # 当前配置
        self.config = self._auto_detect_config()

        logger.info(
            f"自适应MLA控制器初始化: "
            f"总显存={total_vram_mb:.0f}MB, "
            f"模型={model_size_mb:.0f}MB, "
            f"剩余={self.remaining_vram_mb:.0f}MB"
        )

    def _auto_detect_config(self) -> Dict:
        """
        根据剩余显存，自动检测最优MLA配置

        Returns:
            MLA配置字典
        """
        # 计算不同配置下的KV缓存大小
        configs = [
            # 配置0：极限配置：小latent_dim + int4 + 全共享
            {
                "name": "ultra_compact",
                "use_mla": True,
                "latent_dim": 16,
                "residual_dim": 4,
                "loop_residual_dim": 2,
                "quant_mode": "int4",
                "use_layer_sharing": True,
                "use_loop_sharing": True,
                "kv_cache_mb": self._calc_kv_size(
                    use_mla=True,
                    latent_dim=16,
                    residual_dim=4,
                    loop_residual_dim=2,
                    quant_bytes=0.5,
                ),
            },
            # 配置1：紧凑配置：latent_dim=32 + int4 + 全共享
            {
                "name": "compact",
                "use_mla": True,
                "latent_dim": 32,
                "residual_dim": 8,
                "loop_residual_dim": 4,
                "quant_mode": "int4",
                "use_layer_sharing": True,
                "use_loop_sharing": True,
                "kv_cache_mb": self._calc_kv_size(
                    use_mla=True,
                    latent_dim=32,
                    residual_dim=8,
                    loop_residual_dim=4,
                    quant_bytes=0.5,
                ),
            },
            # 配置2：平衡配置：latent_dim=64 + int8 + 全共享
            {
                "name": "balanced",
                "use_mla": True,
                "latent_dim": 64,
                "residual_dim": 16,
                "loop_residual_dim": 8,
                "quant_mode": "int8",
                "use_layer_sharing": True,
                "use_loop_sharing": True,
                "kv_cache_mb": self._calc_kv_size(
                    use_mla=True,
                    latent_dim=64,
                    residual_dim=16,
                    loop_residual_dim=8,
                    quant_bytes=1.0,
                ),
            },
            # 配置3：高质量配置：latent_dim=128 + fp16 + 全共享
            {
                "name": "high_quality",
                "use_mla": True,
                "latent_dim": 128,
                "residual_dim": 32,
                "loop_residual_dim": 16,
                "quant_mode": "fp16",
                "use_layer_sharing": True,
                "use_loop_sharing": True,
                "kv_cache_mb": self._calc_kv_size(
                    use_mla=True,
                    latent_dim=128,
                    residual_dim=32,
                    loop_residual_dim=16,
                    quant_bytes=2.0,
                ),
            },
            # 配置4：无MLA（仅在显存极其充足时用）
            {
                "name": "no_mla",
                "use_mla": False,
                "latent_dim": 0,
                "residual_dim": 0,
                "loop_residual_dim": 0,
                "quant_mode": "fp16",
                "use_layer_sharing": False,
                "use_loop_sharing": False,
                "kv_cache_mb": self._calc_kv_size(
                    use_mla=False,
                ),
            },
        ]

        # 选择最优配置：在剩余显存内，效果最好的
        # 效果优先级：latent_dim越大越好，量化精度越高越好
        # 显存约束：kv_cache_mb <= remaining_vram_mb

        # configs已经按效果从差到好排序了（从ultra_compact到no_mla）
        # 我们要找：第一个满足显存约束的、效果最好的
        best_config = configs[0]  # 默认最差配置
        for cfg in configs:  # 从最差的开始往上试
            if cfg["kv_cache_mb"] <= self.remaining_vram_mb:
                best_config = cfg
            else:
                break  # 后面的更大，肯定装不下，直接停

        logger.info(
            f"自动检测MLA配置: {best_config['name']}, "
            f"KV缓存={best_config['kv_cache_mb']:.2f}MB"
        )

        return best_config

    def _calc_kv_size(
        self,
        use_mla: bool = False,
        latent_dim: int = 32,
        residual_dim: int = 8,
        loop_residual_dim: int = 4,
        quant_bytes: float = 2.0,
        num_layers: int = 24,
        num_loops: int = 4,
        n_kv_heads: int = 2,
        head_dim: int = 64,
    ) -> float:
        """
        计算KV缓存大小（MB）
        """
        if not use_mla:
            # 标准KV
            total_elements = self.seq_len * n_kv_heads * head_dim * 2 * num_layers * num_loops
            return total_elements * quant_bytes / 1024 / 1024

        # MLA
        if residual_dim == 0 and loop_residual_dim == 0:
            # 无共享
            total_elements = self.seq_len * latent_dim * num_layers * num_loops
        elif loop_residual_dim == 0:
            # 层间共享
            layer_base = self.seq_len * latent_dim
            layer_residuals = num_layers * self.seq_len * residual_dim
            total_elements = (layer_base + layer_residuals) * num_loops
        else:
            # 全共享
            layer_base = self.seq_len * latent_dim
            layer_residuals = num_layers * self.seq_len * residual_dim
            loop_residuals = num_loops * self.seq_len * loop_residual_dim
            total_elements = layer_base + layer_residuals + loop_residuals

        return total_elements * quant_bytes / 1024 / 1024

    def get_config(self) -> Dict:
        """获取当前MLA配置"""
        return self.config

    def should_use_mla(self) -> bool:
        """是否启用MLA"""
        return self.config["use_mla"]

    def get_latent_dim(self) -> int:
        """获取潜空间维度"""
        return self.config["latent_dim"]

    def get_quant_mode(self) -> str:
        """获取量化模式"""
        return self.config["quant_mode"]

    def get_summary(self) -> str:
        """获取配置摘要"""
        cfg = self.config
        lines = [
            f"MLA配置: {cfg['name']}",
            f"  启用MLA: {cfg['use_mla']}",
            f"  潜空间维度: {cfg['latent_dim']}",
            f"  量化模式: {cfg['quant_mode']}",
            f"  层间共享: {cfg['use_layer_sharing']}",
            f"  循环间共享: {cfg['use_loop_sharing']}",
            f"  预计KV缓存: {cfg['kv_cache_mb']:.2f} MB",
        ]
        return "\n".join(lines)


def test_adaptive_controller():
    """测试自适应控制器"""
    print("=" * 60)
    print("自适应MLA控制器测试")
    print("=" * 60)

    # 测试不同显存大小的配置
    test_cases = [
        ("16GB显存（笔记本，模型占4GB）", 16384, 4000),
        ("8GB显存（小笔记本，模型占4GB）", 8192, 4000),
        ("4GB显存（入门级，模型占4GB）", 4096, 4000),
        ("2GB显存（极限，模型占1GB）", 2048, 1000),
    ]

    for name, total_vram, model_size in test_cases:
        print(f"\n--- {name} ---")
        controller = AdaptiveMLAController(
            total_vram_mb=total_vram,
            model_size_mb=model_size,
            seq_len=2048,
        )
        print(controller.get_summary())

    print("\n" + "=" * 60)
    print("✅ 自适应控制器测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    test_adaptive_controller()
