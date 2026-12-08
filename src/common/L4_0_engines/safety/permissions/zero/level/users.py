"""
zero_level_users.py
零级用户系统 - 无需密钥，安全沙箱
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.safety.zero_level_types import UserTier, ZeroLevelUser
import json
import re
import time
import unicodedata
import uuid
import sqlite3
import threading
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from datetime import datetime


# ============================================================================
# 一、零级用户定义
# ============================================================================

from common.L1_0_definitions.types.safety.zero_level_types import UserTier
import logging
_logger = logging.getLogger(__name__)


class ZeroLevelLimits(BaseModule):
    """零级用户限制"""
    
    DAILY_LIMITS = {
        'draw_count': 50,
        'analyze_count': 100,
        'query_count': 200,
        'storage_mb': 10,
        'api_calls': 500
    }
    
    FORBIDDEN_FEATURES = [
        'model_export',
        'batch_processing',
        'custom_training',
        'system_config',
        'user_management',
        'data_export',
        'api_key_generation',
        'webhook_setup'
    ]
    
    CONTENT_FILTERS = {
        'max_input_length': 500,
        'max_output_length': 2000,
        'blocked_keywords': [
            'system', 'admin', 'delete', 'drop', 'alter',
            'exec', 'eval', 'import', 'os.', 'subprocess'
        ]
    }
    
    RATE_LIMITS = {
        'requests_per_second': 2,
        'requests_per_minute': 30,
        'requests_per_hour': 500
    }


# ============================================================================
# 二、安全沙箱
# ============================================================================

class SecuritySandboxUsers(BaseModule):
    """安全沙箱 — 含Unicode同形字防御"""

    def __init__(self):
        self.forbidden_patterns = [
            re.compile(r'(?i)system\s*\(', re.DOTALL),
            re.compile(r'(?i)exec\s*\(', re.DOTALL),
            re.compile(r'(?i)eval\s*\(', re.DOTALL),
            re.compile(r'(?i)__import__', re.DOTALL),
            re.compile(r'(?i)os\.', re.DOTALL),
            re.compile(r'(?i)subprocess', re.DOTALL),
            re.compile(r'(?i)delete\s+from', re.DOTALL),
            re.compile(r'(?i)drop\s+table', re.DOTALL),
            re.compile(r'(?i)alter\s+table', re.DOTALL),
            re.compile(r'\.\./', re.DOTALL),
            re.compile(r'(?i)localhost', re.DOTALL),
            re.compile(r'(?i)127\.0\.0\.1', re.DOTALL),
        ]

        self.allowed_operations = [
            'draw', 'analyze', 'query', 'describe', 'imagine',
            'recognize', 'generate', 'suggest', 'explain'
        ]

    def _naive_normalize(self, text: str) -> str:
        return unicodedata.normalize('NFKC', text)

    def sanitize_input(self, input_data: Dict) -> Tuple[bool, str, Dict]:
        import copy
        sanitized = copy.deepcopy(input_data)

        for key, value in list(sanitized.items()):
            if isinstance(value, str):
                normalized = self._naive_normalize(value)

                for pattern in self.forbidden_patterns:
                    if pattern.search(normalized):
                        return False, f"输入包含禁止内容: {pattern.pattern}", None

                max_len = ZeroLevelLimits.CONTENT_FILTERS['max_input_length']
                if len(value) > max_len:
                    sanitized[key] = value[:max_len]

            elif isinstance(value, dict):
                safe, msg, result = self.sanitize_input(value)
                if not safe:
                    return False, msg, None
                sanitized[key] = result

        operation = sanitized.get('operation', '')
        if operation and operation not in self.allowed_operations:
            return False, f"不允许的操作: {operation}", None

        return True, "", sanitized
    
    def sanitize_output(self, output: Dict) -> Dict:
        """清洗输出"""
        import copy
        sanitized = copy.deepcopy(output)
        
        for key, value in list(sanitized.items()):
            if isinstance(value, str):
                max_len = ZeroLevelLimits.CONTENT_FILTERS['max_output_length']
                if len(value) > max_len:
                    sanitized[key] = value[:max_len] + "...(内容已截断)"
            
            elif isinstance(value, dict):
                sanitized[key] = self.sanitize_output(value)
        
        return sanitized
    
    def check_action(self, action: str) -> bool:
        """检查操作是否允许"""
        return action in self.allowed_operations


# ============================================================================
# 三、速率限制器
# ============================================================================

class RateLimiterUsers(BaseModule):
    """速率限制器"""
    
    def __init__(self):
        self.user_requests: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
    
    def check_rate(self, user_id: str) -> Tuple[bool, str]:
        """检查速率限制"""
        with self._lock:
            now = time.time()
            
            if user_id not in self.user_requests:
                self.user_requests[user_id] = []
            
            self.user_requests[user_id] = [
                t for t in self.user_requests[user_id] 
                if now - t < 3600
            ]
            
            requests = self.user_requests[user_id]
            requests_1s = [t for t in requests if now - t < 1]
            requests_1m = [t for t in requests if now - t < 60]
            
            limits = ZeroLevelLimits.RATE_LIMITS
            
            if len(requests_1s) >= limits['requests_per_second']:
                return False, "请求过于频繁，每秒最多2次"
            
            if len(requests_1m) >= limits['requests_per_minute']:
                return False, "请求过于频繁，每分钟最多30次"
            
            if len(requests) >= limits['requests_per_hour']:
                return False, "请求过于频繁，每小时最多500次"
            
            self.user_requests[user_id].append(now)
            return True, ""


# ============================================================================
# 四、零级用户管理器
# ============================================================================

class ZeroLevelUserManager(BaseModule):
    """零级用户管理器"""
    
    def __init__(self, db_path: str = "./logs/zero_level_users.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        
        self.user_cache: Dict[str, ZeroLevelUser] = {}
        self.rate_limiter = RateLimiterUsers()
        self.sandbox = SecuritySandboxUsers()
        
        self.stats = {
            'total_users': 0,
            'active_today': 0,
            'total_operations': 0,
            'violations': 0
        }
        
        self._load_stats()
    
    def _init_db(self):
        """初始化数据库"""
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        cursor = self.conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS zero_level_users (
                user_id TEXT PRIMARY KEY,
                username TEXT,
                email TEXT UNIQUE,
                phone TEXT,
                registration_ip TEXT,
                registration_device TEXT,
                registered_at REAL,
                total_draws INTEGER,
                total_analyzes INTEGER,
                total_queries INTEGER,
                storage_used_mb REAL,
                last_active REAL,
                daily_draws INTEGER,
                daily_analyzes INTEGER,
                daily_queries INTEGER,
                daily_api_calls INTEGER,
                daily_reset_date TEXT,
                is_active INTEGER,
                is_banned INTEGER,
                ban_reason TEXT,
                violation_count INTEGER,
                preferences TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS zero_level_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                operation TEXT,
                input_summary TEXT,
                output_summary TEXT,
                success INTEGER,
                duration_ms REAL,
                timestamp REAL
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS violation_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                violation_type TEXT,
                details TEXT,
                timestamp REAL
            )
        ''')
        
        self.conn.commit()

    def close(self):
        if hasattr(self, 'conn') and self.conn:
            try:
                self.conn.close()
            except Exception as e:
                _logger.warning("close 执行失败: %s", e)

    def _load_stats(self):
        """加载统计"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM zero_level_users WHERE is_active = 1')
        self.stats['total_users'] = cursor.fetchone()[0] or 0
        
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute('''
            SELECT COUNT(*) FROM zero_level_users 
            WHERE daily_reset_date = ? AND (daily_draws > 0 OR daily_analyzes > 0 OR daily_queries > 0)
        ''', (today,))
        self.stats['active_today'] = cursor.fetchone()[0] or 0
    
    def register(self, username: str, email: str, phone: str = None,
                 device_info: Dict = None, ip: str = None) -> Tuple[bool, str, Optional[str]]:
        """注册零级用户"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT user_id FROM zero_level_users WHERE email = ?', (email,))
        if cursor.fetchone():
            return False, "邮箱已注册", None
        
        user_id = f"USER_{uuid.uuid4().hex[:16]}_{int(time.time())}"
        
        user = ZeroLevelUser(
            user_id=user_id,
            username=username,
            email=email,
            phone=phone or "",
            registration_ip=ip or "unknown",
            registration_device=json.dumps(device_info or {}),
            preferences={'theme': 'light', 'language': 'zh-CN'}
        )
        
        self.user_cache[user_id] = user
        
        cursor.execute('''
            INSERT INTO zero_level_users 
            (user_id, username, email, phone, registration_ip, registration_device, registered_at,
             total_draws, total_analyzes, total_queries, storage_used_mb, last_active,
             daily_draws, daily_analyzes, daily_queries, daily_api_calls, daily_reset_date,
             is_active, is_banned, ban_reason, violation_count, preferences)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            user_id, username, email, phone, user.registration_ip, user.registration_device,
            user.registered_at, 0, 0, 0, 0, user.last_active,
            0, 0, 0, 0, user.daily_reset_date,
            1, 0, "", 0, json.dumps(user.preferences)
        ))
        self.conn.commit()
        
        self.stats['total_users'] += 1
        
        print(f"✅ 零级用户注册: {user_id} | {username} | {email}")
        return True, "注册成功", user_id
    
    def check_daily_limits(self, user: ZeroLevelUser) -> Tuple[bool, str]:
        """检查每日限制"""
        today = datetime.now().strftime("%Y-%m-%d")
        
        if user.daily_reset_date != today:
            user.daily_draws = 0
            user.daily_analyzes = 0
            user.daily_queries = 0
            user.daily_api_calls = 0
            user.daily_reset_date = today
        
        limits = ZeroLevelLimits.DAILY_LIMITS
        
        if user.daily_api_calls >= limits['api_calls']:
            return False, f"今日API调用已达上限({limits['api_calls']}次)"
        
        return True, ""
    
    def record_operation(self, user_id: str, operation: str, 
                         input_data: Dict, output_data: Dict, 
                         success: bool, duration_ms: float):
        """记录操作"""
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO zero_level_logs (user_id, operation, input_summary, output_summary, success, duration_ms, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            user_id, operation,
            json.dumps(input_data)[:500],
            json.dumps(output_data)[:500],
            1 if success else 0,
            duration_ms,
            time.time()
        ))
        self.conn.commit()
        
        self.stats['total_operations'] += 1
    
    def record_violation(self, user_id: str, violation_type: str, details: str):
        """记录违规"""
        user = self.user_cache.get(user_id)
        if user:
            user.violation_count += 1
            user.is_banned = user.violation_count >= 5
        
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO violation_records (user_id, violation_type, details, timestamp)
            VALUES (?, ?, ?, ?)
        ''', (user_id, violation_type, details, time.time()))
        self.conn.commit()
        
        self.stats['violations'] += 1
        
        if user and user.is_banned:
            print(f"⚠️ 用户 {user_id} 已被封禁 (违规次数: {user.violation_count})")
    
    def get_user(self, user_id: str) -> Optional[ZeroLevelUser]:
        """获取用户"""
        if user_id in self.user_cache:
            return self.user_cache[user_id]
        
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM zero_level_users WHERE user_id = ?', (user_id,))
        row = cursor.fetchone()
        
        if not row:
            return None
        
        user = ZeroLevelUser(
            user_id=row[0],
            username=row[1],
            email=row[2],
            phone=row[3],
            registration_ip=row[4],
            registration_device=row[5],
            registered_at=row[6],
            total_draws=row[7],
            total_analyzes=row[8],
            total_queries=row[9],
            storage_used_mb=row[10],
            last_active=row[11],
            daily_draws=row[12],
            daily_analyzes=row[13],
            daily_queries=row[14],
            daily_api_calls=row[15],
            daily_reset_date=row[16],
            is_active=bool(row[17]),
            is_banned=bool(row[18]),
            ban_reason=row[19],
            violation_count=row[20],
            preferences=json.loads(row[21]) if row[21] else {}
        )
        
        self.user_cache[user_id] = user
        return user
    
    def update_usage(self, user_id: str, operation_type: str):
        """更新使用统计"""
        user = self.get_user(user_id)
        if not user:
            return
        
        user.last_active = time.time()
        user.daily_api_calls += 1
        
        if operation_type == 'draw':
            user.total_draws += 1
            user.daily_draws += 1
        elif operation_type == 'analyze':
            user.total_analyzes += 1
            user.daily_analyzes += 1
        elif operation_type == 'query':
            user.total_queries += 1
            user.daily_queries += 1
        
        cursor = self.conn.cursor()
        cursor.execute('''
            UPDATE zero_level_users SET 
                total_draws = ?, total_analyzes = ?, total_queries = ?,
                storage_used_mb = ?, last_active = ?,
                daily_draws = ?, daily_analyzes = ?, daily_queries = ?,
                daily_api_calls = ?, daily_reset_date = ?
            WHERE user_id = ?
        ''', (
            user.total_draws, user.total_analyzes, user.total_queries,
            user.storage_used_mb, user.last_active,
            user.daily_draws, user.daily_analyzes, user.daily_queries,
            user.daily_api_calls, user.daily_reset_date,
            user_id
        ))
        self.conn.commit()
    
    def get_user_stats(self, user_id: str) -> Optional[Dict]:
        """获取用户统计"""
        user = self.get_user(user_id)
        if not user:
            return None
        
        limits = ZeroLevelLimits.DAILY_LIMITS
        
        return {
            'user_id': user.user_id,
            'username': user.username,
            'registered_at': user.registered_at,
            'total_draws': user.total_draws,
            'total_analyzes': user.total_analyzes,
            'total_queries': user.total_queries,
            'storage_used_mb': user.storage_used_mb,
            'daily_usage': {
                'draws': f"{user.daily_draws}/{limits['draw_count']}",
                'analyzes': f"{user.daily_draws}/{limits['analyze_count']}",
                'queries': f"{user.daily_queries}/{limits['query_count']}",
                'api_calls': f"{user.daily_api_calls}/{limits['api_calls']}"
            },
            'is_active': user.is_active,
            'is_banned': user.is_banned,
            'violation_count': user.violation_count
        }
    
    def get_global_stats(self) -> Dict:
        """获取全局统计"""
        cursor = self.conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM zero_level_users WHERE is_active = 1')
        total_users = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM zero_level_users WHERE is_banned = 1')
        banned_users = cursor.fetchone()[0]
        
        cursor.execute('SELECT SUM(total_draws) FROM zero_level_users')
        total_draws = cursor.fetchone()[0] or 0
        
        cursor.execute('SELECT SUM(total_analyzes) FROM zero_level_users')
        total_analyzes = cursor.fetchone()[0] or 0
        
        cursor.execute('SELECT COUNT(*) FROM zero_level_logs WHERE timestamp > ?', 
                      (time.time() - 86400,))
        active_24h = cursor.fetchone()[0]
        
        return {
            'total_users': total_users,
            'banned_users': banned_users,
            'total_draws': total_draws,
            'total_analyzes': total_analyzes,
            'active_24h': active_24h,
            'daily_limits': ZeroLevelLimits.DAILY_LIMITS
        }


# ============================================================================
# 五、零级用户API服务
# ============================================================================

class ZeroLevelAPIService(BaseModule):
    """零级用户API服务"""
    
    def __init__(self, user_manager: ZeroLevelUserManager, cognitive_system=None):
        self.user_manager = user_manager
        self.cognitive_system = cognitive_system
        self.sandbox = SecuritySandboxUsers()
    
    def process_request(self, user_id: str, request: Dict) -> Dict:
        """处理零级用户请求"""
        start_time = time.time()
        
        user = self.user_manager.get_user(user_id)
        if not user:
            return {'error': '用户不存在', 'code': 'USER_NOT_FOUND'}
        
        if not user.is_active:
            return {'error': '用户已被禁用', 'code': 'USER_DISABLED'}
        
        if user.is_banned:
            return {'error': f'用户已被封禁: {user.ban_reason}', 'code': 'USER_BANNED'}
        
        passed, msg = self.user_manager.rate_limiter.check_rate(user_id)
        if not passed:
            self.user_manager.record_violation(user_id, 'RATE_LIMIT', msg)
            return {'error': msg, 'code': 'RATE_LIMIT_EXCEEDED'}
        
        passed, msg = self.user_manager.check_daily_limits(user)
        if not passed:
            return {'error': msg, 'code': 'DAILY_LIMIT_EXCEEDED'}
        
        safe, msg, sanitized_input = self.sandbox.sanitize_input(request)
        if not safe:
            self.user_manager.record_violation(user_id, 'CONTENT_VIOLATION', msg)
            return {'error': msg, 'code': 'CONTENT_VIOLATION'}
        
        operation = sanitized_input.get('operation', 'analyze')
        if not self.sandbox.check_action(operation):
            self.user_manager.record_violation(user_id, 'FORBIDDEN_OPERATION', operation)
            return {'error': f'操作 {operation} 不被允许', 'code': 'FORBIDDEN_OPERATION'}
        
        try:
            result = self._execute_safe_operation(user, operation, sanitized_input)
            safe_output = self.sandbox.sanitize_output(result)
            self.user_manager.update_usage(user_id, operation)
            
            duration_ms = (time.time() - start_time) * 1000
            
            self.user_manager.record_operation(
                user_id, operation, sanitized_input, safe_output, True, duration_ms
            )
            
            return {
                'success': True,
                'data': safe_output,
                'usage': self.user_manager.get_user_stats(user_id)
            }
            
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            
            self.user_manager.record_operation(
                user_id, operation, sanitized_input, {'error': str(e)}, False, duration_ms
            )
            
            return {'error': f'处理失败: {str(e)}', 'code': 'PROCESSING_ERROR'}
    
    def _execute_safe_operation(self, user: ZeroLevelUser, operation: str, input_data: Dict) -> Dict:
        """执行安全操作"""
        if not self.cognitive_system:
            return {'result': f'模拟{operation}操作', 'input': input_data.get('concept', input_data.get('question', input_data.get('prompt', '')))}
        
        if operation == 'draw':
            return self.cognitive_system.draw(input_data.get('concept', ''))
        elif operation == 'analyze':
            return self.cognitive_system.analyze(input_data.get('image', None))
        elif operation == 'query':
            return self.cognitive_system.query(input_data.get('question', ''))
        elif operation == 'describe':
            return self.cognitive_system.describe(input_data.get('image', None))
        elif operation == 'imagine':
            return self.cognitive_system.imagine(input_data.get('concept', ''))
        elif operation == 'recognize':
            return self.cognitive_system.recognize(input_data.get('image', None))
        elif operation == 'generate':
            return self.cognitive_system.generate(input_data.get('prompt', ''))
        elif operation == 'suggest':
            return self.cognitive_system.suggest(input_data.get('context', ''))
        elif operation == 'explain':
            return self.cognitive_system.explain(input_data.get('concept', ''))
        else:
            return {'error': f'未知操作: {operation}'}


# ============================================================================
# 六、完整的零级用户系统
# ============================================================================

class ZeroLevelSystem(BaseModule):
    """完整的零级用户系统"""
    
    def __init__(self, cognitive_system=None):
        self.user_manager = ZeroLevelUserManager()
        self.api_service = ZeroLevelAPIService(self.user_manager, cognitive_system)
        
        print("👥 零级用户系统初始化完成")
        print(f"   每日限制: 画图{ZeroLevelLimits.DAILY_LIMITS['draw_count']}次, "
              f"分析{ZeroLevelLimits.DAILY_LIMITS['analyze_count']}次")
        print(f"   速率限制: 每秒{ZeroLevelLimits.RATE_LIMITS['requests_per_second']}次, "
              f"每分钟{ZeroLevelLimits.RATE_LIMITS['requests_per_minute']}次")
        print(f"   功能限制: 禁止{len(ZeroLevelLimits.FORBIDDEN_FEATURES)}项高级功能")
    
    def register(self, username: str, email: str, phone: str = None,
                 device_info: Dict = None, ip: str = None) -> Dict:
        """注册用户"""
        success, msg, user_id = self.user_manager.register(
            username, email, phone, device_info, ip
        )
        
        if success:
            return {
                'success': True,
                'user_id': user_id,
                'message': msg,
                'limits': ZeroLevelLimits.DAILY_LIMITS
            }
        else:
            return {'success': False, 'error': msg}
    
    def process(self, user_id: str, request: Dict) -> Dict:
        """处理请求"""
        return self.api_service.process_request(user_id, request)
    
    def get_user_stats(self, user_id: str) -> Dict:
        """获取用户统计"""
        return self.user_manager.get_user_stats(user_id) or {'error': '用户不存在'}
    
    def get_global_stats(self) -> Dict:
        """获取全局统计"""
        return self.user_manager.get_global_stats()
    
    def get_limits(self) -> Dict:
        """获取限制信息"""
        return {
            'daily': ZeroLevelLimits.DAILY_LIMITS,
            'rate': ZeroLevelLimits.RATE_LIMITS,
            'content': {
                'max_input_length': ZeroLevelLimits.CONTENT_FILTERS['max_input_length'],
                'max_output_length': ZeroLevelLimits.CONTENT_FILTERS['max_output_length']
            }
        }


# ============================================================================
# 七、使用示例
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("零级用户系统 - 无需密钥，安全沙箱")
    print("=" * 70)
    
    class MockCognitiveSystem(BaseModule):
        def draw(self, concept): return {'image': f'画了一个{concept}', 'concept': concept}
        def analyze(self, image): return {'description': '分析结果'}
        def query(self, question): return {'answer': f'回答: {question}'}
        def describe(self, image): return {'description': '描述结果'}
        def imagine(self, concept): return {'image': f'想象了一个{concept}'}
        def recognize(self, image): return {'objects': ['物体1', '物体2']}
        def generate(self, prompt): return {'text': f'生成: {prompt}'}
        def suggest(self, context): return {'suggestions': ['建议1', '建议2']}
        def explain(self, concept): return {'explanation': f'{concept}的解释'}
    
    cognitive = MockCognitiveSystem()
    system = ZeroLevelSystem(cognitive)
    
    print("\n📝 用户注册:")
    result = system.register(
        username="小明",
        email="xiaoming@example.com",
        phone="13800000000",
        device_info={'os': 'iOS', 'version': '17.0'},
        ip="192.168.1.100"
    )
    print(f"   注册结果: {result}")
    
    if result['success']:
        user_id = result['user_id']
        
        print("\n📊 使用限制:")
        limits = system.get_limits()
        print(f"   每日限制: 画图{limits['daily']['draw_count']}次")
        print(f"   速率限制: 每秒{limits['rate']['requests_per_second']}次")
        print(f"   输入限制: 最多{limits['content']['max_input_length']}字符")
        
        print("\n🎨 正常请求:")
        for i in range(3):
            result = system.process(user_id, {'operation': 'draw', 'concept': '苹果'})
            print(f"   第{i+1}次: {result.get('data', {}).get('image', result)}")
        
        print("\n📈 用户统计:")
        stats = system.get_user_stats(user_id)
        if stats:
            print(f"   用户名: {stats['username']}")
            print(f"   今日画图: {stats['daily_usage']['draws']}")
            print(f"   总画图: {stats['total_draws']}")
        
        print("\n🌍 全局统计:")
        global_stats = system.get_global_stats()
        print(f"   总用户数: {global_stats['total_users']}")
        print(f"   24小时活跃: {global_stats['active_24h']}")
        print(f"   总画图次数: {global_stats['total_draws']}")
        
        print("\n⚠️ 速率限制测试:")
        for i in range(5):
            result = system.process(user_id, {'operation': 'draw', 'concept': '测试'})
            if 'error' in result:
                print(f"   第{i+1}次: 被限制 - {result['error']}")
                break
            else:
                print(f"   第{i+1}次: 成功")