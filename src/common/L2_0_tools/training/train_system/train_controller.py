# -*- coding: utf-8 -*-
"""
训练控制器模块

提供统一的训练入口，支持：
- 配置化训练
- 增量训练
- 自动数据发现
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import os
import json
from typing import Dict, List, Optional

from .train_config import TrainConfig
from .data_manager import DataManager
from .training_engine import TrainingEngine
from .train_monitor import TrainMonitor


class TrainController(ToolBase):
    """训练控制器"""
    
    def __init__(self):
        self.config = None
        self.data_manager = None
        self.engine = None
        self.monitor = None
    
    def load_config(self, config_path: str) -> bool:
        """加载配置文件"""
        try:
            self.config = TrainConfig.from_file(config_path)
            errors = self.config.validate()
            
            if errors:
                print("❌ 配置验证失败:")
                for err in errors:
                    print(f"  - {err}")
                return False
            
            print(f"✅ 配置加载成功: {self.config.name}")
            return True
        except Exception as e:
            print(f"❌ 加载配置失败: {e}")
            return False
    
    def create_config(self, name: str, dataset_paths: List[str], **kwargs) -> TrainConfig:
        """创建配置"""
        config = TrainConfig(name=name, **kwargs)
        
        for path in dataset_paths:
            if os.path.exists(path):
                ds_name = os.path.basename(path)
                config.add_dataset(name=ds_name, path=path)
        
        return config
    
    def prepare_data(self, data_dir: str = path_canon.canonicalize("data/datasets")) -> List:
        """准备数据加载器"""
        self.data_manager = DataManager(data_dir=data_dir)
        datasets = self.data_manager.discover_datasets()
        
        loaders = []
        for ds in datasets:
            if ds.file_count > 0:
                loader = self.data_manager.create_data_loader(
                    ds.name,
                    batch_size=self.config.training.batch_size,
                    shuffle=self.config.training.shuffle,
                    max_samples=self.config.training.batch_size * 10  # 限制数据量用于演示
                )
                loader.name = ds.name
                loaders.append(loader)
                print(f"📥 已准备数据集: {ds.name} ({ds.file_count} 文件)")
        
        return loaders
    
    def run(self, config_path: Optional[str] = None, config: Optional[TrainConfig] = None) -> Dict:
        """执行训练"""
        # 加载配置
        if config:
            self.config = config
        elif config_path:
            if not self.load_config(config_path):
                return {'status': 'failed', 'error': '配置加载失败'}
        else:
            return {'status': 'failed', 'error': '需要提供配置'}
        
        # 准备数据
        data_loaders = self.prepare_data()
        
        if not data_loaders:
            return {'status': 'failed', 'error': '未找到可用数据集'}
        
        # 创建监控器
        self.monitor = TrainMonitor()
        self.monitor.start()
        
        # 创建引擎并训练
        self.engine = TrainingEngine(self.config)
        results = self.engine.run_training(data_loaders, self.monitor)
        
        # 生成报告
        self.monitor.end()
        report_path = self.monitor.generate_report()
        print(f"📝 训练报告已生成: {report_path}")
        
        results['report_path'] = report_path
        return results
    
    def run_incremental(self, config_path: str, new_data_paths: List[str] = None):
        """增量训练"""
        print("🔄 启动增量训练...")
        
        # 加载现有配置
        if not self.load_config(config_path):
            return {'status': 'failed', 'error': '配置加载失败'}
        
        # 添加新数据
        if new_data_paths:
            for path in new_data_paths:
                if os.path.exists(path):
                    ds_name = os.path.basename(path)
                    self.config.add_dataset(name=ds_name, path=path)
                    print(f"✨ 添加新数据集: {ds_name}")
        
        # 保存更新后的配置
        self.config.to_file(config_path)
        
        # 执行训练
        return self.run(config=self.config)
    
    @staticmethod
    def create_default_config(output_path: str = None):
        """创建默认配置"""
        if output_path is None:
            try:
                from common.L3_0_base.config.config_router import get_config_path
                output_path = get_config_path("default_train_config", required=False) \
                    or "configs/services/training/default_train_config.json"
            except Exception:
                output_path = "configs/services/training/default_train_config.json"
        config = TrainConfig(
            name="default_training",
            description="默认训练配置",
            training=TrainConfig.__dataclass_fields__['training'].default_factory()
        )
        
        # 添加常见数据集路径
        common_paths = [
            "legalbench_corporate_lobbying",
            "livebench_reasoning",
            "VLFeedback/VLFeedback"
        ]
        
        for path in common_paths:
            if os.path.exists(path):
                config.add_dataset(name=os.path.basename(path), path=path)
        
        config.to_file(output_path)
        print(f"✅ 默认配置已创建: {output_path}")
        return config
