# -*- coding: utf-8 -*-
# 提升归位记录（2026-07-07，P3-5）：
#   原位置: common.L2_0_tools.tools_core.tool.system_core
#   新位置: common.L4_0_engines.infra.tool_system.system_core  (本文件)
#   原因:   BaseModule 子类是行为类，应在 L4 引擎层而非 L2 工具层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
#   依赖:   tool_runner / code_runner / tool_handlers 保留在 L2，通过绝对路径导入
"""
工具系统核心子模块

包含：ToolSystem 类、create_tool_system
内置工具实现已拆分至 tool_handlers.py
从 tool_system.py 拆分，行数 ≤200
"""
from common.L3_0_base import BaseModule

import time
import statistics
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, Future

from common.L2_0_tools.tools_core.tool_runner import ToolResult, ToolCacheToolRunner
from common.L2_0_tools.tools_core.code_runner import CodeRunner
from common.L2_0_tools.tools_core.tool_handlers import ToolHandlers


class ToolSystem(BaseModule):
    def __init__(self, enable_cache: bool = True, cache_size: int = 100):
        self.logger = None
        self.tools: Dict[str, Callable] = {}
        self.tool_metadata: Dict[str, Dict[str, Any]] = {}
        self.code_runner = CodeRunner()
        self.cache = ToolCacheToolRunner(max_size=cache_size) if enable_cache else None
        self._async_executor = ThreadPoolExecutor(max_workers=8)
        self._setup_default_tools()

    def _setup_default_tools(self):
        th = ToolHandlers
        self.register_tool('echo', th.echo, '回声工具', '返回输入的内容')
        self.register_tool('add', th.add, '加法工具', '计算两个数的和')
        self.register_tool('subtract', th.subtract, '减法工具', '计算两个数的差')
        self.register_tool('multiply', th.multiply, '乘法工具', '计算两个数的积')
        self.register_tool('divide', th.divide, '除法工具', '计算两个数的商')
        self.register_tool('code_run',
                           lambda code, ct="python", t=60, cwd=None, ss=None:
                           th.code_run(self.code_runner, code, ct, t, cwd, ss),
                           '代码执行', '执行Python或Shell代码')
        self.register_tool('file_read', th.file_read_handler,
                           '文件读取', '读取文件内容')
        self.register_tool('file_write', th.file_write_handler,
                           '文件写入', '写入文件内容')
        self.register_tool('file_patch', th.file_patch_handler,
                           '文件修改', '局部修改文件')
        self.register_tool('file_exists', th.file_exists,
                           '文件检查', '检查文件是否存在')
        self.register_tool('dir_list', th.dir_list,
                           '目录列表', '列出目录内容')
        self.register_tool('get_time', th.get_time,
                           '获取时间', '获取当前时间')

    def register_tool(self, name: str, callback: Callable, description: str,
                      help_text: str, cacheable: bool = False) -> None:
        self.tools[name] = {
            'name': name, 'callback': callback,
            'description': description, 'help_text': help_text,
            'cacheable': cacheable
        }
        self.tool_metadata[name] = {
            'description': description, 'help_text': help_text,
            'cacheable': cacheable,
            'registered_at': datetime.now().isoformat()
        }

    def unregister_tool(self, name: str) -> bool:
        if name in self.tools:
            del self.tools[name]
            if name in self.tool_metadata:
                del self.tool_metadata[name]
            return True
        return False

    def execute_tool(self, name: str, use_cache: bool = True,
                     **kwargs) -> Dict[str, Any]:
        if name not in self.tools:
            return {'status': 'error', 'message': f'Tool {name} not found'}
        if use_cache and self.cache and \
           self.tool_metadata.get(name, {}).get('cacheable', False):
            args_tuple = tuple(sorted(kwargs.items()))
            cached_result = self.cache.get(name, args_tuple, ())
            if cached_result is not None:
                result = cached_result.copy()
                result['cached'] = True
                return result
        try:
            start_time = time.time()
            result = self.tools[name]['callback'](**kwargs)
            if isinstance(result, ToolResult):
                result_dict = result.to_dict()
            else:
                result_dict = result if isinstance(result, dict) else {
                    'status': 'success', 'result': result}
            result_dict['execution_time_ms'] = (
                time.time() - start_time) * 1000
            if use_cache and self.cache and \
               self.tool_metadata.get(name, {}).get('cacheable', False):
                args_tuple = tuple(sorted(kwargs.items()))
                self.cache.set(name, args_tuple, (), result_dict)
            return result_dict
        except Exception as e:
            return {'status': 'error', 'message': str(e),
                    'execution_time_ms': 0}

    def execute_tool_async(self, name: str, **kwargs) -> Future:
        return self._async_executor.submit(self.execute_tool, name, **kwargs)

    def list_tools(self) -> List[Dict[str, str]]:
        return [
            {'name': t['name'], 'description': t['description'],
             'help_text': t['help_text']}
            for t in self.tools.values()
        ]

    def get_tool_info(self, name: str) -> Optional[Dict[str, str]]:
        if name in self.tool_metadata:
            return self.tool_metadata[name]
        return self.tools.get(name)

    def get_status(self) -> Dict[str, Any]:
        return {
            'status': 'running',
            'tools_count': len(self.tools),
            'tools': list(self.tools.keys()),
            'cache_enabled': self.cache is not None,
            'async_workers': self._async_executor._max_workers
        }

    def clear_cache(self) -> None:
        if self.cache:
            self.cache.clear()

    def shutdown(self):
        self.code_runner.stop_all()
        self._async_executor.shutdown(wait=False)
        self.tools.clear()

    def benchmark(self, iterations: int = 100) -> Dict[str, Any]:
        echo_times = []
        for _ in range(iterations):
            start = time.time()
            self.execute_tool('echo', text='test')
            echo_times.append((time.time() - start) * 1000)
        return {
            'iterations': iterations,
            'echo_avg_ms': statistics.mean(echo_times),
            'echo_median_ms': statistics.median(echo_times),
            'echo_min_ms': min(echo_times),
            'echo_max_ms': max(echo_times)
        }


def create_tool_system(enable_cache: bool = True) -> ToolSystem:
    return ToolSystem(enable_cache=enable_cache)


if __name__ == "__main__":
    ts = create_tool_system()
    result = ts.execute_tool('echo', text='Hello, World!')
    print("Echo:", result)
    result = ts.execute_tool('add', a=10, b=20)
    print("Add:", result)
    result = ts.execute_tool(
        'code_run', code='print("Hello from Python!")',
        code_type='python', timeout=10)
    print("Code Run:", result)
    result = ts.execute_tool('get_time')
    print("Time:", result)
    print("\nAvailable tools:", ts.list_tools())
    benchmark = ts.benchmark(iterations=50)
    print("\nBenchmark:", benchmark)
