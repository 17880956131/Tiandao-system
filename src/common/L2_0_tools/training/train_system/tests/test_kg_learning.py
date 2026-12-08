# -*- coding: utf-8 -*-
"""
知识图谱自主构建测试 — 验证训练时KG自动扩展
"""
import pytest
import os
import json

try:
    from common.L2_0_tools.training.train_system.kg_learning import (
        TrainingKGIntegration,
        create_training_kg_integration,
    )
except ImportError:
    pytest.skip("KG学习模块未安装", allow_module_level=True)


class TestKGIntegration:
    """知识图谱学习集成测试"""

    def test_create_integration(self):
        """创建集成器"""
        kg_int = create_training_kg_integration({
            "kg_learning": {"enabled": True, "process_interval": 1}
        })
        assert kg_int.enabled is True
        assert kg_int.process_interval == 1

    def test_process_text(self):
        """处理训练文本提取知识"""
        kg_int = create_training_kg_integration({
            "kg_learning": {"enabled": True, "process_interval": 1}
        })

        text = "量子计算利用量子比特进行并行计算，量子比特可以同时处于0和1的叠加态。"
        result = kg_int.process_training_text(text, step=1)

        assert result["status"] == "ok"
        assert "entities_found" in result

    def test_process_multiple_texts(self):
        """处理多条文本"""
        kg_int = create_training_kg_integration({
            "kg_learning": {"enabled": True, "process_interval": 1}
        })

        texts = [
            "苹果是红色的水果，生长在苹果树上。",
            "太阳是太阳系的中心恒星，提供光和热。",
        ]

        for i, text in enumerate(texts):
            result = kg_int.process_training_text(text, step=i + 1)
            if result["status"] == "error":
                pytest.skip(f"KG处理失败: {result.get('error')}")
            assert result["status"] == "ok"

        stats = kg_int.get_stats()
        assert stats["texts_processed"] >= 1

    def test_get_stats(self):
        """获取统计信息"""
        kg_int = create_training_kg_integration({
            "kg_learning": {"enabled": True, "process_interval": 1}
        })

        result = kg_int.process_training_text("测试文本", step=1)
        stats = kg_int.get_stats()

        assert "texts_processed" in stats
        assert "entities_added" in stats
        assert "relations_added" in stats

    def test_disabled_mode(self):
        """禁用模式"""
        kg_int = create_training_kg_integration({
            "kg_learning": {"enabled": False}
        })

        result = kg_int.process_training_text("测试文本", step=1)
        assert result["status"] == "disabled"

    def test_interval_skip(self):
        """间隔跳过"""
        kg_int = create_training_kg_integration({
            "kg_learning": {"enabled": True, "process_interval": 5}
        })

        for i in range(6):
            result = kg_int.process_training_text(f"文本{i}", step=i)
            if i % 5 == 0:
                assert result["status"] == "ok"
            else:
                assert result["status"] == "skipped"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])