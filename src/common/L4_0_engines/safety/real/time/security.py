# -*- coding: utf-8 -*-
"""
real_time_security.py
实时实体检测 + OpenClaw安全加固
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.safety.security_entity_types import EntityType, SecurityEntity
import hashlib
import json
import time
import uuid
import re
import threading
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque


class RealTimeEntityDetector(BaseModule):
    """实时实体检测器"""
    
    def __init__(self):
        self.entities: Dict[str, SecurityEntity] = {}
        self._lock = threading.Lock()
        self.behavior_baselines: Dict[str, Dict] = {}
        self.threat_indicators: List[Dict] = []
        self._load_threat_indicators()
    
    def _load_threat_indicators(self):
        """加载威胁指标"""
        self.threat_indicators = [
            {'pattern': r'(?i)(system|exec|eval|__import__|os\.|subprocess)', 'risk': 'injection'},
            {'pattern': r'(?i)(DROP|DELETE|ALTER|TRUNCATE|UPDATE).+(TABLE|DATABASE)', 'risk': 'sql_injection'},
            {'pattern': r'\.\./\.\./', 'risk': 'path_traversal'},
            {'pattern': r'(?i)(<script|javascript:|onclick|onload)', 'risk': 'xss'},
            {'pattern': r'(?i)(sudo|chmod|chown|passwd)', 'risk': 'privilege_escalation'},
            {'pattern': r'(?i)(admin|root|superuser)', 'risk': 'privilege_escalation'},
            {'pattern': r'(?i)(while\s*True|for\s*\(|loop|recursion)', 'risk': 'resource_exhaustion'},
            {'pattern': r'(?i)(password|secret|key|token|credential)', 'risk': 'data_leak'},
            {'pattern': r'(?i)(http://|https://|curl|wget|nc|netcat)', 'risk': 'network_attack'},
        ]
    
    def register_entity(self, entity_id: str, entity_type: EntityType, fingerprint: str) -> SecurityEntity:
        """注册实体"""
        with self._lock:
            entity = SecurityEntity(entity_id=entity_id, entity_type=entity_type, fingerprint=fingerprint)
            self.entities[entity_id] = entity
            self.behavior_baselines[entity_id] = {'avg_interval': 0, 'avg_parameters': 0, 'success_rate': 1.0, 'samples': 0}
            return entity
    
    def update_entity_behavior(self, entity_id: str, action: str, parameters: Dict, success: bool):
        """更新实体行为"""
        with self._lock:
            if entity_id not in self.entities:
                return
            entity = self.entities[entity_id]
            entity.last_seen = time.time()
            entity.behavior_history.append({'action': action, 'parameters': parameters, 'success': success, 'timestamp': time.time()})
            baseline = self.behavior_baselines[entity_id]
            baseline['samples'] += 1
            baseline['success_rate'] = baseline['success_rate'] * 0.9 + (0.1 if success else 0)
            param_count = len(str(parameters))
            baseline['avg_parameters'] = baseline['avg_parameters'] * 0.9 + param_count * 0.1
    
    def detect_anomaly(self, entity_id: str, action: str, parameters: Dict) -> Tuple[bool, float, List[str]]:
        """检测异常行为"""
        with self._lock:
            if entity_id not in self.entities:
                return False, 0.0, []
            entity = self.entities[entity_id]
            baseline = self.behavior_baselines[entity_id]
            risk_score = 0.0
            risk_flags = []
            content_risk, content_flags = self._detect_content_threat(parameters)
            risk_score += content_risk
            risk_flags.extend(content_flags)
            behavior_risk, behavior_flags = self._detect_behavior_anomaly(entity, action, parameters, baseline)
            risk_score += behavior_risk
            risk_flags.extend(behavior_flags)
            freq_risk, freq_flags = self._detect_frequency_anomaly(entity)
            risk_score += freq_risk
            risk_flags.extend(freq_flags)
            if entity.trust_score < 0.5:
                risk_score += 0.3
                risk_flags.append('low_trust')
            is_anomaly = risk_score > 0.5
            return is_anomaly, min(risk_score, 1.0), list(set(risk_flags))
    
    def _detect_content_threat(self, parameters: Dict) -> Tuple[float, List[str]]:
        """检测内容威胁"""
        risk_score = 0.0
        flags = []
        param_str = json.dumps(parameters).lower()
        for indicator in self.threat_indicators:
            if re.search(indicator['pattern'], param_str):
                risk_score += 0.3
                flags.append(indicator['risk'])
        return min(risk_score, 1.0), list(set(flags))
    
    def _detect_behavior_anomaly(self, entity: SecurityEntity, action: str, parameters: Dict, baseline: Dict) -> Tuple[float, List[str]]:
        """检测行为异常"""
        risk_score = 0.0
        flags = []
        param_size = len(str(parameters))
        avg_size = baseline['avg_parameters']
        if avg_size > 0 and param_size > avg_size * 5:
            risk_score += 0.2
            flags.append('unusual_parameter_size')
        if baseline['samples'] > 10:
            recent_success = sum(1 for h in list(entity.behavior_history)[-10:] if h.get('success'))
            if recent_success < 3:
                risk_score += 0.3
                flags.append('sudden_failure')
        return min(risk_score, 1.0), flags
    
    def _detect_frequency_anomaly(self, entity: SecurityEntity) -> Tuple[float, List[str]]:
        """检测频率异常"""
        risk_score = 0.0
        flags = []
        recent = list(entity.behavior_history)[-30:]
        if len(recent) < 10:
            return 0.0, []
        timestamps = [h['timestamp'] for h in recent]
        intervals = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
        if intervals:
            avg_interval = sum(intervals) / len(intervals)
            min_interval = min(intervals)
            if min_interval < 0.1:
                risk_score += 0.4
                flags.append('excessive_frequency')
            if len(intervals) > 5:
                recent_avg = sum(intervals[-5:]) / 5
                if recent_avg < avg_interval * 0.2:
                    risk_score += 0.3
                    flags.append('frequency_spike')
        return min(risk_score, 1.0), flags
    
    def update_trust_score(self, entity_id: str, delta: float):
        """更新信任分数"""
        with self._lock:
            if entity_id in self.entities:
                entity = self.entities[entity_id]
                entity.trust_score = max(0.0, min(1.0, entity.trust_score + delta))
    
    def get_entity_status(self, entity_id: str) -> Optional[Dict]:
        """获取实体状态"""
        with self._lock:
            if entity_id not in self.entities:
                return None
            entity = self.entities[entity_id]
            return {'entity_id': entity.entity_id, 'type': entity.entity_type.value, 'trust_score': entity.trust_score, 'risk_flags': entity.risk_flags, 'last_seen': entity.last_seen, 'behavior_count': len(entity.behavior_history)}


class SecureSessionManager(BaseModule):
    """安全会话管理器"""
    
    def __init__(self):
        self.sessions: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        self.nonce_cache = deque(maxlen=10000)
        self.session_fingerprints: Dict[str, str] = {}
    
    def create_session(self, user_id: str, device_info: Dict, ip: str) -> Tuple[str, str]:
        """创建安全会话"""
        with self._lock:
            session_id = hashlib.sha256(f"{user_id}{time.time()}{uuid.uuid4()}".encode()).hexdigest()
            session_key = hashlib.sha256(f"{session_id}{uuid.uuid4()}".encode()).hexdigest()[:32]
            fingerprint = hashlib.sha256(f"{user_id}{device_info.get('device_id', '')}{ip}".encode()).hexdigest()
            self.sessions[session_id] = {'user_id': user_id, 'session_key': session_key, 'fingerprint': fingerprint, 'device_info': device_info, 'ip': ip, 'created_at': time.time(), 'expires_at': time.time() + 86400, 'last_activity': time.time()}
            self.session_fingerprints[session_id] = fingerprint
            return session_id, session_key
    
    def validate_session(self, session_id: str, session_key: str, nonce: str, fingerprint: str) -> Tuple[bool, Optional[str]]:
        """验证会话"""
        with self._lock:
            if session_id not in self.sessions:
                return False, None
            session = self.sessions[session_id]
            if time.time() > session['expires_at']:
                del self.sessions[session_id]
                return False, None
            if session['session_key'] != session_key:
                return False, None
            if session['fingerprint'] != fingerprint:
                return False, None
            if nonce in self.nonce_cache:
                return False, None
            self.nonce_cache.append(nonce)
            session['last_activity'] = time.time()
            return True, session['user_id']
    
    def refresh_session(self, session_id: str) -> Tuple[bool, str]:
        """刷新会话"""
        with self._lock:
            if session_id not in self.sessions:
                return False, ""
            session = self.sessions[session_id]
            new_key = hashlib.sha256(f"{session_id}{time.time()}{uuid.uuid4()}".encode()).hexdigest()[:32]
            session['session_key'] = new_key
            session['expires_at'] = time.time() + 86400
            return True, new_key
    
    def revoke_session(self, session_id: str):
        """撤销会话"""
        with self._lock:
            if session_id in self.sessions:
                del self.sessions[session_id]
    
    def get_session_info(self, session_id: str) -> Optional[Dict]:
        """获取会话信息"""
        with self._lock:
            if session_id not in self.sessions:
                return None
            session = self.sessions[session_id]
            return {'user_id': session['user_id'], 'created_at': session['created_at'], 'expires_at': session['expires_at'], 'last_activity': session['last_activity']}


class SecureExecutor(BaseModule):
    """安全增强版执行器"""
    
    def __init__(self, executor=None):
        self.executor = executor
        self.detector = RealTimeEntityDetector()
        self.security_config = {'max_parameters_size': 10000, 'max_workflow_steps': 50, 'max_nesting_depth': 5, 'rate_limit': 30, 'require_fingerprint': True, 'sandbox_mode': True}
        self.blacklist = {'users': set(), 'ips': set(), 'tools': set(), 'agents': set()}
        self.audit_log = deque(maxlen=10000)
    
    def _generate_fingerprint(self, user_id: str, session_token: str, device_info: Dict) -> str:
        """生成实体指纹"""
        fingerprint_data = f"{user_id}{session_token}{json.dumps(device_info, sort_keys=True)}"
        return hashlib.sha256(fingerprint_data.encode()).hexdigest()
    
    def _validate_fingerprint(self, entity_id: str, fingerprint: str) -> bool:
        """验证指纹"""
        if entity_id not in self.detector.entities:
            return False
        entity = self.detector.entities[entity_id]
        return entity.fingerprint == fingerprint
    
    def _check_blacklist(self, user_id: str, ip: str) -> bool:
        """检查黑名单"""
        return user_id in self.blacklist['users'] or ip in self.blacklist['ips']
    
    def _sanitize_parameters(self, parameters: Dict, tool_name: str) -> Tuple[bool, Dict, str]:
        """参数清洗"""
        param_str = json.dumps(parameters)
        if len(param_str) > self.security_config['max_parameters_size']:
            return False, {}, "参数过大"
        def get_depth(obj, depth=0):
            if isinstance(obj, dict):
                return max((get_depth(v, depth+1) for v in obj.values()), default=depth)
            elif isinstance(obj, list):
                return max((get_depth(v, depth+1) for v in obj), default=depth)
            return depth
        if get_depth(parameters) > self.security_config['max_nesting_depth']:
            return False, {}, "嵌套过深"
        cleaned = {}
        for key, value in parameters.items():
            if isinstance(value, str):
                cleaned_value = re.sub(r'[;&|`$]', '', value)[:1000]
                cleaned[key] = cleaned_value
            elif isinstance(value, dict):
                success, sub_cleaned, error = self._sanitize_parameters(value, tool_name)
                if not success:
                    return False, {}, error
                cleaned[key] = sub_cleaned
            elif isinstance(value, list):
                cleaned[key] = [self._sanitize_parameters(v, tool_name)[1] if isinstance(v, dict) else v for v in value]
            else:
                cleaned[key] = value
        return True, cleaned, ""
    
    def execute(self, user_id: str, session_token: str, request: Dict, ip: str = None, device_info: Dict = None) -> Dict:
        """安全执行"""
        start_time = time.time()
        if self._check_blacklist(user_id, ip or ''):
            self._audit('BLACKLIST', user_id, request, 'blocked')
            return {'error': '账户已被限制', 'code': 'BLACKLISTED'}
        fingerprint = self._generate_fingerprint(user_id, session_token, device_info or {})
        if user_id not in self.detector.entities:
            self.detector.register_entity(user_id, EntityType.USER, fingerprint)
        else:
            if not self._validate_fingerprint(user_id, fingerprint):
                self._audit('FINGERPRINT_MISMATCH', user_id, request, 'potential_hijack')
                return {'error': '设备验证失败', 'code': 'INVALID_DEVICE'}
        is_anomaly, risk_score, risk_flags = self.detector.detect_anomaly(user_id, request.get('type', 'unknown'), request)
        if is_anomaly:
            self._audit('ANOMALY_DETECTED', user_id, request, f'risk={risk_score}, flags={risk_flags}')
            if risk_score > 0.8:
                self.detector.update_trust_score(user_id, -0.2)
                return {'error': '检测到异常行为，请求已拒绝', 'code': 'ANOMALY_DENIED'}
            if risk_score > 0.5:
                self.detector.update_trust_score(user_id, -0.05)
        success, cleaned_params, error = self._sanitize_parameters(request.get('params', {}), request.get('name', ''))
        if not success:
            self._audit('PARAM_SANITIZE_FAILED', user_id, request, error)
            return {'error': f'参数无效: {error}', 'code': 'INVALID_PARAM'}
        request['params'] = cleaned_params
        permission_check = self._check_permission(user_id, request)
        if not permission_check['allowed']:
            self._audit('PERMISSION_DENIED', user_id, request, permission_check['reason'])
            return {'error': permission_check['reason'], 'code': 'PERMISSION_DENIED'}
        try:
            if self.executor:
                result = self.executor.execute(user_id, request)
            else:
                result = {'success': True, 'output': '模拟执行成功', 'data': request}
            self.detector.update_entity_behavior(user_id, request.get('type', 'unknown'), request, result.get('success', False))
            if result.get('success'):
                self.detector.update_trust_score(user_id, 0.01)
            duration_ms = (time.time() - start_time) * 1000
            self._audit('EXECUTION', user_id, request, f'success={result.get("success")}, duration={duration_ms:.0f}ms')
            return result
        except Exception as e:
            self._audit('EXECUTION_ERROR', user_id, request, str(e))
            self.detector.update_trust_score(user_id, -0.1)
            return {'error': f'执行失败: {str(e)}', 'code': 'EXECUTION_ERROR'}
    
    def _check_permission(self, user_id: str, request: Dict) -> Dict:
        """权限检查"""
        request_name = request.get('name', '')
        high_risk_tools = ['system', 'config', 'export_model', 'delete_data']
        if request_name in high_risk_tools:
            entity = self.detector.entities.get(user_id)
            if not entity or entity.trust_score < 0.7:
                return {'allowed': False, 'reason': '高危操作需要更高信任度'}
        if request.get('type') == 'tool':
            entity = self.detector.entities.get(user_id)
            if entity:
                recent = [h for h in entity.behavior_history if h['timestamp'] > time.time() - 60]
                if len(recent) > self.security_config['rate_limit']:
                    return {'allowed': False, 'reason': '请求过于频繁'}
        return {'allowed': True, 'reason': ''}
    
    def _audit(self, action: str, user_id: str, request: Dict, details: str):
        """审计日志"""
        self.audit_log.append({'action': action, 'user_id': user_id, 'request': request, 'details': details, 'timestamp': time.time()})
    
    def add_to_blacklist(self, user_id: str = None, ip: str = None, reason: str = ""):
        """添加黑名单"""
        if user_id:
            self.blacklist['users'].add(user_id)
        if ip:
            self.blacklist['ips'].add(ip)
        self._audit('BLACKLIST_ADD', user_id or ip or '', {}, reason)
    
    def get_security_status(self) -> Dict:
        """获取安全状态"""
        return {'active_entities': len(self.detector.entities), 'blacklist': {'users': len(self.blacklist['users']), 'ips': len(self.blacklist['ips'])}, 'audit_count': len(self.audit_log), 'config': self.security_config}


class CompleteSecuritySystem(BaseModule):
    """完整安全系统"""
    
    def __init__(self, executor=None):
        self.session_manager = SecureSessionManager()
        self.secure_executor = SecureExecutor(executor)
        self.detector = self.secure_executor.detector
        self.attack_counter: Dict[str, int] = {}
        self.attack_threshold = 5
        print("🛡️ 完整安全系统初始化完成")
        print("   ✅ 实时实体检测")
        print("   ✅ 会话安全增强")
        print("   ✅ 参数清洗防注入")
        print("   ✅ 权限验证")
        print("   ✅ 审计日志")
    
    def authenticate(self, user_id: str, device_info: Dict, ip: str) -> Dict:
        """用户认证"""
        if self._is_banned(user_id, ip):
            return {'success': False, 'error': '账户已被封禁', 'code': 'BANNED'}
        session_id, session_key = self.session_manager.create_session(user_id, device_info, ip)
        nonce = hashlib.sha256(f"{session_id}{time.time()}".encode()).hexdigest()
        return {'success': True, 'session_id': session_id, 'session_key': session_key, 'nonce': nonce, 'expires_in': 86400}
    
    def refresh_nonce(self, session_id: str) -> str:
        """刷新nonce（用于防重放）"""
        return hashlib.sha256(f"{session_id}{time.time()}".encode()).hexdigest()
    
    def execute(self, session_id: str, session_key: str, nonce: str, fingerprint: str, request: Dict, ip: str = None) -> Dict:
        """安全执行请求"""
        valid, user_id = self.session_manager.validate_session(session_id, session_key, nonce, fingerprint)
        if not valid:
            return {'error': '会话无效或已过期', 'code': 'INVALID_SESSION'}
        result = self.secure_executor.execute(user_id, session_id, request, ip, {'fingerprint': fingerprint})
        if 'error' in result and result.get('code') in ['ANOMALY_DENIED', 'PERMISSION_DENIED']:
            self._record_attack(user_id, ip, result['code'])
        return result
    
    def _record_attack(self, user_id: str, ip: str, attack_type: str):
        """记录攻击"""
        key = f"{user_id}:{ip}"
        self.attack_counter[key] = self.attack_counter.get(key, 0) + 1
        if self.attack_counter[key] >= self.attack_threshold:
            self.secure_executor.add_to_blacklist(user_id=user_id, ip=ip, reason=attack_type)
            print(f"⚠️ 封禁攻击源: {user_id}@{ip} ({attack_type})")
    
    def _is_banned(self, user_id: str, ip: str) -> bool:
        """检查是否被封禁"""
        return user_id in self.secure_executor.blacklist['users'] or ip in self.secure_executor.blacklist['ips']
    
    def get_security_report(self) -> Dict:
        """获取安全报告"""
        return {'active_sessions': len(self.session_manager.sessions), 'active_entities': len(self.detector.entities), 'blacklist': {'users': len(self.secure_executor.blacklist['users']), 'ips': len(self.secure_executor.blacklist['ips'])}, 'audit_log_size': len(self.secure_executor.audit_log), 'attack_records': dict(list(self.attack_counter.items())[:10])}
    
    def revoke_session(self, session_id: str):
        """撤销会话"""
        self.session_manager.revoke_session(session_id)
    
    def get_entity_status(self, entity_id: str) -> Optional[Dict]:
        """获取实体状态"""
        return self.detector.get_entity_status(entity_id)


if __name__ == "__main__":
    print("=" * 70)
    print("实时实体检测 + OpenClaw安全加固")
    print("=" * 70)
    
    class MockExecutor(BaseModule):
        def execute(self, user_id, request):
            return {'success': True, 'output': f'执行了{request.get("name", "unknown")}操作', 'data': request}
    
    executor = MockExecutor()
    security = CompleteSecuritySystem(executor)
    
    print("\n🔐 用户认证:")
    auth_result = security.authenticate(user_id="user_12345", device_info={'device_id': 'device_001', 'os': 'iOS'}, ip="192.168.1.100")
    print(f"   认证结果: {auth_result.get('success')}")
    session_id = auth_result.get('session_id')
    session_key = auth_result.get('session_key')
    nonce = auth_result.get('nonce')
    fingerprint = hashlib.sha256(f"user_12345{'device_001'}192.168.1.100".encode()).hexdigest()
    
    print("\n✅ 正常请求:")
    nonce = security.refresh_nonce(session_id)
    result = security.execute(session_id, session_key, nonce, fingerprint, {'type': 'tool', 'name': 'draw', 'params': {'concept': '苹果'}}, ip="192.168.1.100")
    print(f"   结果: {result.get('output', result)}")
    
    print("\n⚠️ 恶意请求（注入）:")
    nonce = security.refresh_nonce(session_id)
    result = security.execute(session_id, session_key, nonce, fingerprint, {'type': 'tool', 'name': 'draw', 'params': {'concept': '苹果; system("rm -rf /")'}}, ip="192.168.1.100")
    print(f"   结果: {result}")
    
    print("\n⚠️ 异常频率测试:")
    for i in range(10):
        nonce = security.refresh_nonce(session_id)
        result = security.execute(session_id, session_key, nonce, fingerprint, {'type': 'tool', 'name': 'draw', 'params': {'concept': f'测试{i}'}}, ip="192.168.1.100")
        if 'error' in result:
            print(f"   第{i+1}次: {result.get('error')}")
            break
    
    print("\n📊 安全报告:")
    report = security.get_security_report()
    print(f"   活跃会话: {report['active_sessions']}")
    print(f"   活跃实体: {report['active_entities']}")
    print(f"   黑名单用户: {report['blacklist']['users']}")
    print(f"   攻击记录: {report['attack_records']}")