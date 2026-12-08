"""空壳重导出: DataCollector
直接从 L4_0_engines.pipelines.infra.adapters 导入（消除 L4→L5 反向依赖）

注意: 原 collector.py 已迁移（C4副本清理 v16.1）。
     此文件是为向后兼容保留的代理。
"""
from common.L4_0_engines.pipelines.infra.adapters import DataCollectorAdapter as DataCollector
