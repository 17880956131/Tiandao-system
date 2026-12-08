# -*- coding: utf-8 -*-
"""
self_programming_module.py
元编程引擎 - 让模型能够自己编写和执行脚本
"""

import ast
import traceback
from typing import Dict, List, Any, Optional, Callable
from pathlib import Path
import tempfile
import time
import hashlib
import threading
import queue

from common.L3_0_base import BaseModule

# ==================== 1. 安全代码沙箱 ====================

import logging
_logger = logging.getLogger(__name__)
class CodeSandbox:
    """
    安全的代码执行沙箱
    限制可用的模块、函数和资源，防止恶意代码影响主系统
    """
    
    ALLOWED_MODULES = {
        'math', 'random', 'itertools', 'collections', 'json', 
        'datetime', 're', 'statistics', 'functools', 'numpy'
    }
    
    FORBIDDEN_ATTRS = {
        '__import__', '__builtins__', 'eval', 'exec', 'compile',
        'open', 'file', 'input', 'globals', 'locals', 'vars',
        '__subclasses__', '__class__', '__bases__', '__mro__',
        'os', 'sys', 'subprocess', 'threading', 'multiprocessing'
    }
    
    MAX_EXECUTION_TIME = 5
    MAX_MEMORY_MB = 100
    
    def __init__(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="cog_script_"))
        self.execution_queue = queue.Queue(maxsize=100)

    def __del__(self):
        try:
            import shutil
            if hasattr(self, 'temp_dir') and self.temp_dir.exists():
                shutil.rmtree(self.temp_dir, ignore_errors=True)
        except Exception as e:
            _logger.debug("__del__ 操作失败: %s", e)

    def execute(self, script: str, context: Dict = None) -> Dict:
        """
        在沙箱中执行脚本
        """
        start_time = time.time()
        
        try:
            ast.parse(script)
        except SyntaxError as e:
            return {
                'success': False,
                'error': f"语法错误: {e}",
                'line': e.lineno
            }
        
        if not self._security_check(script):
            return {
                'success': False,
                'error': "脚本包含禁止的操作"
            }
        
        exec_globals = self._create_safe_globals()
        exec_locals = context or {}
        
        try:
            result = self._run_with_timeout(
                script, exec_globals, exec_locals, 
                self.MAX_EXECUTION_TIME
            )
            
            duration = (time.time() - start_time) * 1000
            
            return {
                'success': True,
                'result': result,
                'duration_ms': duration,
                'globals_created': list(exec_globals.keys()),
                'locals_created': list(exec_locals.keys())
            }
            
        except TimeoutError:
            return {
                'success': False,
                'error': f"执行超时 ({self.MAX_EXECUTION_TIME}秒)"
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'traceback': traceback.format_exc()
            }
    
    def _security_check(self, script: str) -> bool:
        """安全检查"""
        try:
            tree = ast.parse(script)
        except Exception:
            return False
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in self.FORBIDDEN_ATTRS:
                        return False
            
            elif isinstance(node, ast.Attribute):
                if node.attr in self.FORBIDDEN_ATTRS:
                    return False
            
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                base_module = module.split('.')[0]
                if base_module not in self.ALLOWED_MODULES:
                    return False
        
        return True
    
    def _create_safe_globals(self) -> Dict:
        """创建安全的全局命名空间"""
        safe_globals = {
            '__builtins__': {
                'abs': abs, 'all': all, 'any': any, 'bool': bool,
                'dict': dict, 'enumerate': enumerate, 'float': float,
                'int': int, 'len': len, 'list': list, 'max': max,
                'min': min, 'print': print, 'range': range, 'round': round,
                'set': set, 'sorted': sorted, 'str': str, 'sum': sum,
                'tuple': tuple, 'zip': zip
            }
        }
        
        for module_name in self.ALLOWED_MODULES:
            try:
                safe_globals[module_name] = __import__(module_name)
            except ImportError as e:
                _logger.debug("_create_safe_globals 操作失败: %s", e)
        
        return safe_globals
    
    def _run_with_timeout(self, script: str, globals_dict: Dict, 
                          locals_dict: Dict, timeout: float):
        """带超时的执行"""
        result_queue = queue.Queue()
        
        def target():
            try:
                exec(script, globals_dict, locals_dict)
                result_queue.put(('success', locals_dict.get('_result', True)))
            except Exception as e:
                result_queue.put(('error', e))
        
        thread = threading.Thread(target=target)
        thread.daemon = True
        thread.start()
        thread.join(timeout)
        
        if thread.is_alive():
            raise TimeoutError()
        
        status, value = result_queue.get()
        if status == 'error':
            raise value
        return value


# ==================== 2. 脚本生成器 ====================

class ScriptGenerator:
    """
    脚本生成器
    根据自然语言描述生成可执行脚本
    """
    
    def __init__(self, code_sandbox: CodeSandbox):
        self.sandbox = code_sandbox
        self.script_library = {}
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict:
        """加载脚本模板"""
        return {
            'data_processor': '''
def process_data(data):
    """数据处理模板"""
    result = []
    for item in data:
        processed = item
        result.append(processed)
    return result

_result = process_data(data)
''',
            
            'pattern_generator': '''
import math
import random

def generate_pattern(width, height, pattern_type):
    """生成图案"""
    result = [[0 for _ in range(width)] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            if pattern_type == "gradient":
                result[y][x] = x / width
            elif pattern_type == "radial":
                dx = x - width/2
                dy = y - height/2
                result[y][x] = math.sqrt(dx*dx + dy*dy) / (width/2)
            elif pattern_type == "random":
                result[y][x] = random.random()
    
    return result

_result = generate_pattern(width, height, pattern_type)
''',
            
            'analyzer': '''
def analyze(data):
    """数据分析模板"""
    import statistics
    
    if not data:
        return {"error": "空数据"}
    
    return {
        "count": len(data),
        "mean": statistics.mean(data),
        "median": statistics.median(data),
        "stdev": statistics.stdev(data) if len(data) > 1 else 0,
        "min": min(data),
        "max": max(data)
    }

_result = analyze(data)
'''
        }
    
    def generate(self, description: str, context: Dict = None) -> Dict:
        """
        根据描述生成脚本
        """
        description_lower = description.lower()
        
        if any(k in description_lower for k in ['处理', '加工', '转换']):
            template = self.templates['data_processor']
        elif any(k in description_lower for k in ['图案', '生成', '画']):
            template = self.templates['pattern_generator']
        elif any(k in description_lower for k in ['分析', '统计', '计算']):
            template = self.templates['analyzer']
        else:
            template = '''
def custom_function(input_data):
    """自定义函数"""
    return input_data

_result = custom_function(data)
'''
        
        script_id = hashlib.md5(f"{description}{time.time()}".encode()).hexdigest()[:8]
        
        script = {
            'id': script_id,
            'description': description,
            'code': template,
            'created_at': time.time(),
            'context': context or {}
        }
        
        self.script_library[script_id] = script
        
        return {
            'success': True,
            'script_id': script_id,
            'code': template,
            'message': "已生成脚本，请根据需要修改参数"
        }
    
    def edit(self, script_id: str, edits: List[Dict]) -> Dict:
        """
        编辑已有脚本
        edits: [{'type': 'replace', 'old': '...', 'new': '...'}]
        """
        if script_id not in self.script_library:
            return {'success': False, 'error': '脚本不存在'}
        
        script = self.script_library[script_id]
        code = script['code']
        
        for edit in edits:
            if edit['type'] == 'replace':
                code = code.replace(edit['old'], edit['new'])
            elif edit['type'] == 'insert':
                lines = code.split('\n')
                lines.insert(edit['line'], edit['content'])
                code = '\n'.join(lines)
            elif edit['type'] == 'delete':
                lines = code.split('\n')
                if edit['line'] < len(lines):
                    del lines[edit['line']]
                code = '\n'.join(lines)
        
        script['code'] = code
        script['updated_at'] = time.time()
        
        return {
            'success': True,
            'script_id': script_id,
            'code': code
        }
    
    def test(self, script_id: str, test_input: Any) -> Dict:
        """测试脚本"""
        if script_id not in self.script_library:
            return {'success': False, 'error': '脚本不存在'}
        
        script = self.script_library[script_id]
        
        result = self.sandbox.execute(
            script['code'],
            context={'data': test_input, '_result': None}
        )
        
        return result


# ==================== 3. 自编程模块 ====================

class SelfProgrammingModule(BaseModule):
    """
    自编程模块
    让系统能够自己编写、编辑、执行脚本来扩展功能
    """
    
    def __init__(self):
        super().__init__(name='SelfProgrammingModule')
        self.sandbox = CodeSandbox()
        self.generator = ScriptGenerator(self.sandbox)
        
        self.installed_functions: Dict[str, Callable] = {}
        self.execution_history = []
        self.custom_tools = {}
        
        print("🧠 自编程模块初始化完成")
        print("   ✅ 安全沙箱已启动")
        print("   ✅ 脚本生成器已就绪")
    
    def create_function(self, description: str, parameters: Dict) -> Dict:
        """
        创建新函数（自然语言描述）
        """
        result = self.generator.generate(description, parameters)
        
        if not result['success']:
            return result
        
        script_id = result['script_id']
        
        test_result = self.generator.test(script_id, parameters.get('test_input'))
        
        if not test_result.get('success'):
            return {
                'success': False,
                'error': f"脚本测试失败: {test_result.get('error')}",
                'script_id': script_id
            }
        
        function_name = f"custom_{script_id}"
        
        def wrapper(**kwargs):
            return self.generator.sandbox.execute(
                self.generator.script_library[script_id]['code'],
                context={'data': kwargs.get('data'), '_result': None}
            )
        
        self.installed_functions[function_name] = wrapper
        self.custom_tools[function_name] = {
            'script_id': script_id,
            'description': description,
            'created_at': time.time(),
            'parameters': parameters
        }
        
        return {
            'success': True,
            'function_name': function_name,
            'script_id': script_id,
            'test_result': test_result
        }
    
    def execute_script(self, script_id: str, inputs: Dict) -> Dict:
        """
        执行已生成的脚本
        """
        if script_id not in self.generator.script_library:
            return {'success': False, 'error': '脚本不存在'}
        
        script = self.generator.script_library[script_id]
        
        start_time = time.time()
        result = self.sandbox.execute(script['code'], context=inputs)
        duration = (time.time() - start_time) * 1000
        
        self.execution_history.append({
            'script_id': script_id,
            'inputs': inputs,
            'result': result,
            'duration_ms': duration,
            'timestamp': time.time()
        })
        
        return result
    
    def edit_and_reinstall(self, script_id: str, edits: List[Dict]) -> Dict:
        """
        编辑并重新安装脚本
        """
        edit_result = self.generator.edit(script_id, edits)
        
        if not edit_result['success']:
            return edit_result
        
        function_name = None
        for name, info in self.custom_tools.items():
            if info['script_id'] == script_id:
                function_name = name
                break
        
        if function_name:
            def new_wrapper(**kwargs):
                return self.sandbox.execute(
                    self.generator.script_library[script_id]['code'],
                    context={'data': kwargs.get('data'), '_result': None}
                )
            self.installed_functions[function_name] = new_wrapper
            self.custom_tools[function_name]['updated_at'] = time.time()
        
        return {
            'success': True,
            'script_id': script_id,
            'function_name': function_name,
            'new_code': self.generator.script_library[script_id]['code']
        }
    
    def list_functions(self) -> List[Dict]:
        """
        列出所有自建函数
        """
        return [
            {
                'name': name,
                'description': info['description'],
                'created_at': info['created_at'],
                'script_id': info['script_id']
            }
            for name, info in self.custom_tools.items()
        ]
    
    def get_script(self, script_id: str) -> Optional[Dict]:
        """获取脚本内容"""
        return self.generator.script_library.get(script_id)
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'installed_functions': len(self.installed_functions),
            'custom_tools': len(self.custom_tools),
            'total_scripts': len(self.generator.script_library),
            'executions': len(self.execution_history),
            'last_execution': self.execution_history[-1] if self.execution_history else None
        }


# ==================== 4. 集成到执行层 ====================

class SelfProgrammingExecutor:
    """
    自编程执行器
    集成到你的OpenClaw/Agent S执行架构中
    """
    
    def __init__(self, parent_executor=None):
        self.parent = parent_executor
        self.self_programming = SelfProgrammingModule()
        
        self._register_tools()
    
    def _register_tools(self):
        """将自编程能力注册为工具"""
        if hasattr(self.parent, 'register_tool'):
            self.parent.register_tool('create_function', self._tool_create_function)
            self.parent.register_tool('execute_script', self._tool_execute_script)
            self.parent.register_tool('edit_script', self._tool_edit_script)
            self.parent.register_tool('list_functions', self._tool_list_functions)
    
    def _tool_create_function(self, params: Dict) -> Dict:
        """创建新函数"""
        description = params.get('description', '')
        parameters = params.get('parameters', {})
        return self.self_programming.create_function(description, parameters)
    
    def _tool_execute_script(self, params: Dict) -> Dict:
        """执行脚本"""
        script_id = params.get('script_id')
        inputs = params.get('inputs', {})
        return self.self_programming.execute_script(script_id, inputs)
    
    def _tool_edit_script(self, params: Dict) -> Dict:
        """编辑脚本"""
        script_id = params.get('script_id')
        edits = params.get('edits', [])
        return self.self_programming.edit_and_reinstall(script_id, edits)
    
    def _tool_list_functions(self, params: Dict) -> Dict:
        """列出所有函数"""
        return {
            'functions': self.self_programming.list_functions(),
            'count': len(self.self_programming.installed_functions)
        }
    
    def execute(self, user_id: str, request: Dict) -> Dict:
        """
        执行请求（优先尝试自编程）
        """
        if request.get('type') == 'custom_function':
            function_name = request.get('function')
            if function_name in self.self_programming.installed_functions:
                func = self.self_programming.installed_functions[function_name]
                result = func(**request.get('params', {}))
                return result
        
        if request.get('type') == 'create_function':
            return self.self_programming.create_function(
                request.get('description', ''),
                request.get('parameters', {})
            )
        
        if self.parent:
            return self.parent.execute(user_id, request)
        
        return {'success': False, 'error': '未配置父执行器'}


# ==================== 5. 使用示例 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("自编程模块 - 让系统自己构建软件")
    print("=" * 60)
    
    spm = SelfProgrammingModule()
    
    print("\n📝 创建新函数: 数据标准化")
    result = spm.create_function(
        description="数据标准化，将列表数据缩放到0-1之间",
        parameters={'test_input': [1, 2, 3, 4, 5]}
    )
    print(f"   结果: {result['success']}")
    if result['success']:
        print(f"   函数名: {result['function_name']}")
        print(f"   测试结果: {result['test_result']}")
    
    print("\n📋 已安装函数:")
    for func in spm.list_functions():
        print(f"   - {func['name']}: {func['description']}")
    
    if result['success']:
        print("\n⚙️ 执行脚本:")
        exec_result = spm.execute_script(
            result['script_id'],
            {'data': [10, 20, 30, 40, 50]}
        )
        print(f"   执行结果: {exec_result}")
    
    if result['success']:
        print("\n✏️ 编辑脚本（添加平方计算）:")
        edit_result = spm.edit_and_reinstall(
            result['script_id'],
            [{'type': 'replace', 'old': 'processed = item', 'new': 'processed = item * item'}]
        )
        print(f"   编辑结果: {edit_result['success']}")
        
        print("\n🔄 重新测试:")
        new_result = spm.execute_script(
            result['script_id'],
            {'data': [1, 2, 3, 4, 5]}
        )
        print(f"   新结果: {new_result}")
    
    print("\n📊 自编程统计:")
    stats = spm.get_stats()
    print(f"   已安装函数: {stats['installed_functions']}")
    print(f"   总脚本数: {stats['total_scripts']}")
    print(f"   执行次数: {stats['executions']}")