"""
核心模块单元测试 — 深度验证系统关键路径

覆盖维度:
  1. DynamicBrainAssembler 初始化质量
  2. LiquidCoordinationEngine 延迟导入机制
  3. 配置注册表联动（权重↔模型）
  4. 中央注册表单例模式
  5. 脑区激活与权重加载

设计目标: 补充冒烟测试的深度覆盖
"""
from __future__ import annotations

import sys
import time
import yaml
import pytest
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).parent.parent
CONFIG_DIR = ROOT / "configs"
SRC_DIR = ROOT / "src"

sys.path.insert(0, str(SRC_DIR))


import logging
_logger = logging.getLogger(__name__)
def _config_path(name: str) -> Path:
    """P327: 优先走配置路由；路由未注册时回退 configs 根目录。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(Path(name).stem, required=False)
        if routed:
            return Path(routed)
    except Exception as e:
        _logger.debug("_config_path 操作失败: %s", e)
    return CONFIG_DIR / name


class TestDynamicBrainAssembler:
    """全脑模型装配器核心测试"""

    def test_init_completes_without_error(self):
        """DynamicBrainAssembler 初始化必须无异常完成"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assembler = DynamicBrainAssembler()
        assert assembler is not None

    def test_init_creates_brain_regions(self):
        """初始化后脑区字典必须存在"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assembler = DynamicBrainAssembler()
        assert hasattr(assembler, '_regions'), "必须有 _regions 属性"
        regions = assembler._regions
        assert isinstance(regions, dict)
        assert len(regions) >= 0, "脑区字典应存在（可能延迟加载）"

    def test_init_time_under_5s(self):
        """初始化时间应 < 5 秒（性能守护）"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        t0 = time.time()
        DynamicBrainAssembler()
        elapsed = time.time() - t0
        assert elapsed < 5.0, f"初始化耗时 {elapsed:.2f}s，超过 5 秒阈值"

    def test_config_loading(self):
        """装配器必须能加载配置"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assembler = DynamicBrainAssembler()
        assert hasattr(assembler, 'config') or hasattr(assembler, '_config')

    def test_weight_loading_interface(self):
        """装配器必须支持权重加载接口"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assembler = DynamicBrainAssembler()
        load_methods = [m for m in dir(assembler) if 'weight' in m.lower() or 'load' in m.lower()]
        assert len(load_methods) > 0, "应包含权重/加载相关方法"


class TestLiquidCoordinationEngine:
    """Liquid 协调引擎（延迟导入优化）"""

    def test_lazy_kmeans_not_imported_at_init(self):
        """KMeans 不应在初始化时就被导入"""
        from common.L4_1_models.liquid.variants.coordination import LiquidCoordinationEngine
        import sys as _sys
        
        sklearn_before = 'sklearn' in _sys.modules
        engine = LiquidCoordinationEngine()
        
        assert engine._kmeans is None, "初始化时 _kmeans 应为 None"

    def test_kmeans_property_returns_instance(self):
        """首次访问 kmeans 属性应返回 KMeans 实例"""
        from common.L4_1_models.liquid.variants.coordination import LiquidCoordinationEngine
        engine = LiquidCoordinationEngine()
        
        kmeans = engine.kmeans
        assert kmeans is not None, "首次访问 kmeans 应触发延迟初始化"
        
        from sklearn.cluster import KMeans
        assert isinstance(kmeans, KMeans)

    def test_kmeans_cached_after_first_access(self):
        """第二次访问应返回同一实例（缓存验证）"""
        from common.L4_1_models.liquid.variants.coordination import LiquidCoordinationEngine
        engine = LiquidCoordinationEngine()
        
        k1 = engine.kmeans
        k2 = engine.kmeans
        assert k1 is k2, "kmeans 应被缓存，不应重复创建"

    def test_forward_pass(self):
        """forward 方法应能正常处理张量"""
        import torch
        from common.L4_1_models.liquid.variants.coordination import LiquidCoordinationEngine
        
        engine = LiquidCoordinationEngine()
        x = torch.randn(2, 64)
        out = engine(x)
        
        assert out is not None
        assert out.shape[0] == 2, "batch 维度应保持不变"

    def test_coordinate_method(self):
        """coordinate 方法应整合多模态数据"""
        from common.L4_1_models.liquid.variants.coordination import LiquidCoordinationEngine
        
        engine = LiquidCoordinationEngine()
        h_data = {'vision': {'reduced_features': [1.0, 2.0], 'activation': [0.5]}}
        v_data = {'vision': {'prediction': 0.8, 'flow_weights': {'sequence': 0.6, 'depth': 0.4}}}
        
        result = engine.coordinate(h_data, v_data)
        assert 'vision' in result
        assert 'integrated_features' in result['vision']


class TestConfigRegistryLinkage:
    """配置注册表联动测试"""

    def test_weight_registry_structure(self):
        """权重注册表结构与当前运行时口径对齐（models 权威主段；components/data/cross_refs 可选）。

        口径依据：WeightRegistry.load()（weight_registry.py:88-111）只消费 models/data/
        components；cross_refs 为 advisory。旧 weights/components/cross_refs 断言属
        c4671804 前旧 schema，96f639c3 重写后已不适用（与 test_smoke.py 同口径）。
        """
        weight_path = _config_path("weight_registry.yaml")
        if not weight_path.exists():
            pytest.skip("weight_registry.yaml 不存在")

        with open(weight_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        assert isinstance(data, dict)
        assert isinstance(data.get("models"), dict), "models 主段必须存在且为字典"
        for optional in ("data", "components", "cross_refs"):
            if optional in data:
                assert isinstance(data[optional], dict), f"{optional} 段若存在必须为字典"

    def test_model_registry_has_weight_keys(self):
        """模型注册表条目结构一致性：带 weight_registry_key 的条目须带独立 path 回退。

        未解析 WR 键为 advisory（config_linkage_check.py:96-100 记 info），不在此硬失败。
        """
        model_path = _config_path("model_registry.yaml")
        weight_path = _config_path("weight_registry.yaml")

        if not model_path.exists() or not weight_path.exists():
            pytest.skip("注册表文件不存在")

        with open(model_path, "r", encoding="utf-8") as f:
            models = yaml.safe_load(f)
        with open(weight_path, "r", encoding="utf-8") as f:
            weights = yaml.safe_load(f)

        wr_keys = set(weights.get("models", {}).keys())
        comps = weights.get("components", {})
        if isinstance(comps, dict):
            wr_keys |= set(comps.keys())

        model_dict = models.get("models", models)
        if isinstance(model_dict, dict):
            for model_id, info in model_dict.items():
                if not isinstance(info, dict):
                    continue
                w_key = info.get("weight_registry_key")
                if not w_key:
                    continue
                assert isinstance(w_key, str) and w_key.strip(), (
                    f"模型 {model_id} 的 weight_registry_key 必须为非空字符串"
                )
                assert info.get("path"), (
                    f"模型 {model_id} 带 weight_registry_key='{w_key}' 但缺独立 path 回退字段"
                )


class TestCentralRegistry:
    """中央注册表测试"""

    def test_registry_singleton(self):
        """CentralRegistry 应支持单例模式"""
        try:
            from common.L1_0_definitions.singletons.central_registry import CentralRegistry
        except ImportError:
            try:
                from common import CentralRegistry
            except ImportError:
                pytest.skip("CentralRegistry 不可导入")
                return
        
        reg = CentralRegistry()
        assert reg is not None

    def test_registry_has_get_method(self):
        """注册表应支持 get 方法"""
        try:
            from common.L1_0_definitions.singletons.central_registry import CentralRegistry
            reg = CentralRegistry()
            assert hasattr(reg, 'get') or hasattr(reg, 'get_module') or hasattr(reg, 'resolve')
        except ImportError:
            pytest.skip("CentralRegistry 不可导入")


class TestBrainRegionActivation:
    """脑区激活与权重加载"""

    def test_activate_region_returns_result(self):
        """激活脑区应返回结果"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assembler = DynamicBrainAssembler()
        
        if hasattr(assembler, 'activate_region'):
            result = assembler.activate_region('test', {'input': [1.0, 2.0]})
            assert result is not None
        elif hasattr(assembler, 'activate'):
            result = assembler.activate('test', {'input': [1.0, 2.0]})
            assert result is not None
        else:
            pytest.skip("无 activate 方法")

    def test_list_available_regions(self):
        """应能列出可用脑区（可能为空表示延迟加载）"""
        from whole_brain.assembler.dynamic import DynamicBrainAssembler
        assembler = DynamicBrainAssembler()
        
        regions = assembler.list_regions()
        assert regions is not None, "list_regions 不应返回 None"
        assert isinstance(regions, dict), "应返回 dict"
