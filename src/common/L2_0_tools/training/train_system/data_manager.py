# -*- coding: utf-8 -*-
"""
数据管理器模块

负责：
- 自动发现数据集
- 数据加载和预处理
- 增量数据检测
- 数据缓存管理
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import os
import glob
import json
import pickle
import hashlib
from typing import Dict, List, Optional, Any, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DataRecord:
    """数据记录"""
    id: str
    data: Any
    source: str
    timestamp: float
    metadata: Dict = field(default_factory=dict)


@dataclass
class DatasetInfo:
    """数据集信息"""
    name: str
    path: str
    file_count: int
    total_size: int
    sample_count: int = 0
    file_patterns: List[str] = field(default_factory=lambda: ["*.jsonl"])
    last_modified: float = 0.0
    checksum: str = ""


class DataManager(ToolBase):
    """数据管理器"""
    
    def __init__(self, data_dir: str = path_canon.canonicalize("data/datasets"), cache_dir: str = path_canon.canonicalize("data/cache")):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.datasets: Dict[str, DatasetInfo] = {}
        self._cache: Dict[str, List[DataRecord]] = {}
        self._load_cache()
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _compute_checksum(self, file_paths: List[str]) -> str:
        """计算文件校验和"""
        hash_obj = hashlib.sha256()
        for path in sorted(file_paths):
            with open(path, 'rb') as f:
                hash_obj.update(f.read(65536))
        return hash_obj.hexdigest()[:16]
    
    def discover_datasets(self, patterns: List[str] = None) -> List[DatasetInfo]:
        """自动发现数据集"""
        if patterns is None:
            patterns = ["*.jsonl", "*.parquet"]
        
        datasets = []
        for root, dirs, files in os.walk(self.data_dir):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            
            matching_files = []
            for pattern in patterns:
                matching_files.extend(glob.glob(os.path.join(root, pattern)))
            
            if matching_files:
                rel_path = os.path.relpath(root, self.data_dir)
                name = rel_path.replace(os.sep, '_') or "root"
                
                total_size = sum(os.path.getsize(f) for f in matching_files)
                last_modified = max(os.path.getmtime(f) for f in matching_files)
                checksum = self._compute_checksum(matching_files)
                
                info = DatasetInfo(
                    name=name,
                    path=root,
                    file_count=len(matching_files),
                    total_size=total_size,
                    file_patterns=patterns,
                    last_modified=last_modified,
                    checksum=checksum
                )
                
                # 检查是否有新数据
                if name in self.datasets:
                    old_checksum = self.datasets[name].checksum
                    if checksum != old_checksum:
                        print(f"🔄 检测到数据集更新: {name}")
                else:
                    print(f"✨ 发现新数据集: {name}")
                
                self.datasets[name] = info
                datasets.append(info)
        
        return datasets
    
    def load_dataset(self, name: str, max_samples: Optional[int] = None) -> Iterator[dict]:
        """加载数据集（迭代器方式）"""
        if name not in self.datasets:
            raise ValueError(f"数据集 {name} 不存在")
        
        info = self.datasets[name]
        cache_key = f"{name}_{info.checksum}"
        
        # 检查缓存
        if cache_key in self._cache:
            records = self._cache[cache_key]
            for record in records[:max_samples]:
                yield record.data
            return
        
        # 加载数据
        records = []
        file_paths = []
        for pattern in info.file_patterns:
            file_paths.extend(glob.glob(os.path.join(info.path, pattern)))
        
        for file_path in file_paths:
            ext = os.path.splitext(file_path)[1].lower()
            
            if ext == '.jsonl':
                records.extend(self._load_jsonl(file_path, max_samples, len(records)))
            elif ext == '.parquet':
                records.extend(self._load_parquet(file_path, max_samples, len(records)))
            
            if max_samples and len(records) >= max_samples:
                break
        
        # 更新缓存
        info.sample_count = len(records)
        self._cache[cache_key] = records
        
        for record in records:
            yield record.data
    
    def _load_jsonl(self, file_path: str, max_samples: Optional[int], current_count: int) -> List[DataRecord]:
        """加载JSONL文件"""
        records = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if max_samples and current_count + len(records) >= max_samples:
                    break
                
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    records.append(DataRecord(
                        id=f"{os.path.basename(file_path)}_{line_num}",
                        data=data,
                        source=file_path,
                        timestamp=os.path.getmtime(file_path)
                    ))
                except json.JSONDecodeError:
                    continue
        
        return records
    
    def _load_parquet(self, file_path: str, max_samples: Optional[int], current_count: int) -> List[DataRecord]:
        """加载Parquet文件"""
        records = []
        try:
            import pyarrow.parquet as pq
            table = pq.read_table(file_path)
            df = table.to_pandas()
            
            for idx, row in df.iterrows():
                if max_samples and current_count + len(records) >= max_samples:
                    break
                
                records.append(DataRecord(
                    id=f"{os.path.basename(file_path)}_{idx}",
                    data=row.to_dict(),
                    source=file_path,
                    timestamp=os.path.getmtime(file_path)
                ))
        except ImportError:
            print("⚠️ 需要安装 pyarrow 来读取 Parquet 文件")
        
        return records
    
    def get_dataset_info(self, name: str) -> Optional[DatasetInfo]:
        """获取数据集信息"""
        return self.datasets.get(name)
    
    def list_datasets(self) -> List[str]:
        """列出所有数据集名称"""
        return list(self.datasets.keys())
    
    def has_new_data(self, name: str) -> bool:
        """检查数据集是否有新数据"""
        if name not in self.datasets:
            return True
        
        info = self.datasets[name]
        current_checksum = self._compute_checksum(
            glob.glob(os.path.join(info.path, "*"))
        )
        return current_checksum != info.checksum
    
    def _load_cache(self):
        """加载缓存"""
        cache_file = os.path.join(self.cache_dir, "data_manager_cache.pkl")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    self._cache = pickle.load(f)
            except Exception:
                self._cache = {}
    
    def _save_cache(self):
        """保存缓存"""
        cache_file = os.path.join(self.cache_dir, "data_manager_cache.pkl")
        with open(cache_file, 'wb') as f:
            pickle.dump(self._cache, f)
    
    def clear_cache(self):
        """清除缓存"""
        self._cache.clear()
        self._save_cache()
    
    def create_data_loader(self, name: str, batch_size: int = 32, 
                          shuffle: bool = True, max_samples: Optional[int] = None):
        """创建数据加载器"""
        data = list(self.load_dataset(name, max_samples))
        
        class DataLoader(ToolBase):
            def __init__(self, data_list, batch_size, shuffle):
                self.data = data_list
                self.batch_size = batch_size
                self.shuffle = shuffle
                self.index = 0
            
            def __iter__(self):
                self.index = 0
                if self.shuffle:
                    np.random.shuffle(self.data)
                return self
            
            def __next__(self):
                if self.index >= len(self.data):
                    raise StopIteration
                
                end = min(self.index + self.batch_size, len(self.data))
                batch = self.data[self.index:end]
                self.index = end
                return batch
            
            def __len__(self):
                return (len(self.data) + self.batch_size - 1) // self.batch_size
        
        return DataLoader(data, batch_size, shuffle)
