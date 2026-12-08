# -*- coding: utf-8 -*-
"""
model_loader.py
部署与缓存：智能加载系统

智能加载策略：
1. 尝试下载真实模型
2. 失败则使用本地缓存
3. 再次失败则使用 Mock
4. 支持权重分离存储（Transformer vs 认知模块）

目录结构：
weights/
├── transformer/
│   ├── base_model.pth
│   ├── sliding_window.pth
│   └── four_head.pth
├── cognitive/
│   ├── consciousness_matrix.pth
│   └── reflection_engine.pth
└── cache/
    └── checkpoints/
"""
from common.L3_0_base import BaseModule

import torch
import torch.nn as nn
import os
import json
import shutil
from typing import Dict, Optional, Type, Callable

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR
import logging
_logger = logging.getLogger(__name__)


# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
except ImportError as e:
    _logger.debug("model_loader 执行失败: %s", e)
    WeightRegistry = None


def _resolve_cache_dir() -> str:
    try:
        if WeightRegistry is None:
            raise ImportError("WeightRegistry 不可用")
        wr = WeightRegistry()
        wr.load()
        root = wr._config.get("global", {}).get("data_root", "data")
        return os.path.join(wr._expand_path(root), "cache", "weights")
    except Exception as e:
        _logger.warning("_resolve_cache_dir 执行失败: %s", e)
        return str(WEIGHTS_DIR / "cache")
import time

from ._types import LoadStrategy, LoadResult, ModelMetadata


class ModelCache(BaseModule):
    """模型缓存管理器"""

    def __init__(self, cache_dir: str = None):
        super().__init__(name='ModelCache')
        if cache_dir is None:
            cache_dir = _resolve_cache_dir()
        self.cache_dir = cache_dir
        self.metadata_file = os.path.join(cache_dir, "metadata.json")
        self.metadata: Dict[str, ModelMetadata] = {}
        
        os.makedirs(cache_dir, exist_ok=True)
        self._load_metadata()
    
    def _load_metadata(self):
        """加载元数据"""
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.metadata = {k: ModelMetadata(**v) for k, v in data.items()}
    
    def _save_metadata(self):
        """保存元数据"""
        data = {k: v.__dict__ for k, v in self.metadata.items()}
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_path(self, model_name: str) -> str:
        """获取缓存路径"""
        return os.path.join(self.cache_dir, f"{model_name}.pth")
    
    def exists(self, model_name: str) -> bool:
        """检查模型是否存在"""
        path = self.get_path(model_name)
        return os.path.exists(path)
    
    def save(self, model_name: str, model: nn.Module, metadata: ModelMetadata):
        """保存模型到缓存"""
        path = self.get_path(model_name)
        torch.save(model.state_dict(), path)
        
        self.metadata[model_name] = metadata
        self._save_metadata()
        
        print(f"✅ 模型已缓存: {model_name} -> {path}")
    
    def load(self, model_name: str) -> Optional[Dict]:
        """从缓存加载模型"""
        path = self.get_path(model_name)
        if not os.path.exists(path):
            return None
        
        try:
            state_dict = torch.load(path, map_location='cpu')
            return state_dict
        except Exception as e:
            print(f"❌ 加载缓存失败: {model_name}, {e}")
            return None
    
    def clear(self, model_name: Optional[str] = None):
        """清除缓存"""
        if model_name:
            path = self.get_path(model_name)
            if os.path.exists(path):
                os.remove(path)
                if model_name in self.metadata:
                    del self.metadata[model_name]
                self._save_metadata()
                print(f"🗑️ 已清除缓存: {model_name}")
        else:
            # 清除所有
            if os.path.exists(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                os.makedirs(self.cache_dir, exist_ok=True)
            self.metadata = {}
            self._save_metadata()
            print("🗑️ 已清除所有缓存")
    
    def list_models(self) -> list:
        """列出所有缓存的模型"""
        return list(self.metadata.keys())


class MockModel(nn.Module):
    """Mock 模型（用于开发/测试）"""
    
    def __init__(self, d_model: int = 512, num_classes: int = 3):
        super().__init__()
        
        self.linear = nn.Linear(d_model, num_classes)
        self.d_model = d_model
        
        print("🤖 使用 Mock 模型")
    
    def forward(self, x):
        """前向传播"""
        # 返回随机 logits
        batch_size = x.size(0)
        return torch.randn(batch_size, 3)


class SmartModelLoader(BaseModule):
    """
    智能模型加载器

    支持多种加载策略和降级方案
    """

    def __init__(
        self,
        cache_dir: str = None,
        strategy: LoadStrategy = LoadStrategy.MOCK_FALLBACK
    ):
        super().__init__(name='SmartModelLoader')
        self.cache = ModelCache(cache_dir)
        self.strategy = strategy
        
        # 模型注册表
        self.model_registry: Dict[str, Type[nn.Module]] = {}
        
        print(f"🧠 智能模型加载器初始化完成 (策略: {strategy.value})")
    
    def register_model(self, name: str, model_class: Type[nn.Module]):
        """注册模型类"""
        self.model_registry[name] = model_class
        print(f"📝 已注册模型: {name}")
    
    def load(
        self,
        model_name: str,
        model_class: Optional[Type[nn.Module]] = None,
        config: Optional[Dict] = None,
        download_fn: Optional[Callable] = None,
        **kwargs
    ) -> LoadResult:
        """
        智能加载模型
        
        参数:
            model_name: 模型名称
            model_class: 模型类（如果不提供，使用注册的类）
            config: 模型配置
            download_fn: 下载函数（可选）
        
        返回:
            LoadResult: 加载结果
        """
        start_time = time.time()
        
        # 获取模型类
        if model_class is None:
            model_class = self.model_registry.get(model_name)
            if model_class is None:
                return LoadResult(
                    success=False,
                    model=None,
                    source='none',
                    error=f"模型类未注册: {model_name}",
                    load_time=time.time() - start_time
                )
        
        # 创建模型实例
        try:
            if config:
                model = model_class(**config, **kwargs)
            else:
                model = model_class(**kwargs)
        except Exception as e:
            return LoadResult(
                success=False,
                model=None,
                source='init',
                error=f"模型初始化失败: {e}",
                load_time=time.time() - start_time
            )
        
        # 尝试加载权重
        loaded = False
        source = 'init'
        
        # 策略1：优先下载
        if self.strategy in (LoadStrategy.DOWNLOAD_ONLY, LoadStrategy.DOWNLOAD_THEN_CACHE):
            if download_fn:
                try:
                    state_dict = download_fn(model_name)
                    model.load_state_dict(state_dict)
                    loaded = True
                    source = 'download'
                    print(f"📥 已下载并加载模型: {model_name}")
                except Exception as e:
                    print(f"⚠️ 下载失败: {model_name}, {e}")
        
        # 策略2：使用缓存
        if not loaded and self.strategy in (
            LoadStrategy.CACHE_ONLY,
            LoadStrategy.DOWNLOAD_THEN_CACHE,
            LoadStrategy.CACHE_THEN_DOWNLOAD,
            LoadStrategy.MOCK_FALLBACK
        ):
            state_dict = self.cache.load(model_name)
            if state_dict:
                try:
                    model.load_state_dict(state_dict)
                    loaded = True
                    source = 'cache'
                    print(f"💾 已从缓存加载模型: {model_name}")
                except Exception as e:
                    print(f"⚠️ 缓存加载失败: {model_name}, {e}")
        
        # 策略3：回退到下载
        if not loaded and self.strategy == LoadStrategy.CACHE_THEN_DOWNLOAD:
            if download_fn:
                try:
                    state_dict = download_fn(model_name)
                    model.load_state_dict(state_dict)
                    loaded = True
                    source = 'download'
                    print(f"📥 已下载并加载模型: {model_name}")
                except Exception as e:
                    print(f"⚠️ 下载失败: {model_name}, {e}")
        
        # 策略4：Mock 降级
        if not loaded and self.strategy == LoadStrategy.MOCK_FALLBACK:
            model = MockModel(
                d_model=config.get('d_model', 512) if config else 512,
                num_classes=3
            )
            loaded = True
            source = 'mock'
            print(f"🤖 已使用 Mock 模型: {model_name}")
        
        # 保存到缓存（如果从下载加载）
        if source == 'download' and loaded:
            metadata = ModelMetadata(
                name=model_name,
                version='1.0.0',
                created_at=time.strftime('%Y-%m-%d %H:%M:%S')
            )
            self.cache.save(model_name, model, metadata)
        
        return LoadResult(
            success=loaded,
            model=model,
            source=source,
            load_time=time.time() - start_time
        )


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("="*70)
    print("🤖 智能模型加载系统演示")
    print("="*70)
    
    # 创建加载器
    loader = SmartModelLoader(
        strategy=LoadStrategy.MOCK_FALLBACK
    )
    
    # 注册模型
    # [修复 2026-08-17 懒加载死引用] four.head.four_head_compat 无实现 → 演示跳过
    try:
        from .four.head.four_head_compat import FourHeadAttention
    except ImportError as e:
        _logger.debug("model_loader 执行失败: %s", e)
        print("⚠ four_head_compat 不可用，模型加载演示跳过")
        raise SystemExit(0)
    
    loader.register_model('four_head', FourHeadAttention)
    
    # 模拟下载函数
    def mock_download(name):
        print(f"正在模拟下载 {name}...")
        time.sleep(0.5)
        return {}  # 返回空状态
    
    # 测试加载
    print("\n🧪 测试加载:")
    
    result = loader.load(
        'four_head',
        model_class=FourHeadAttention,
        config={'d_model': 128, 'd_k': 16, 'num_heads': 8},
        download_fn=mock_download
    )
    
    print("\n加载结果:")
    print(f"  成功: {result.success}")
    print(f"  来源: {result.source}")
    print(f"  耗时: {result.load_time:.3f}s")
    print(f"  错误: {result.error}")
    
    # 测试缓存
    print("\n💾 缓存操作:")
    print(f"  缓存的模型: {loader.cache.list_models()}")
    
    # 测试 Mock 模型
    print("\n🤖 测试 Mock 模型:")
    mock = MockModel(d_model=128)
    x = torch.randn(2, 10, 128)
    output = mock(x)
    print(f"  Mock 输出形状: {output.shape}")
    
    print("\n✅ 智能模型加载系统演示完成")