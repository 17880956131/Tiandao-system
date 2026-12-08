"""
commercial_cognitive_system.py
商业化认知系统 - 多租户 + 联邦学习 + 持续进化
整合现有 CognitiveSystem 实现多用户支持
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
import hashlib
import json
import uuid
import time
import numpy as np
from typing import Dict, List, Any
from pathlib import Path
import threading
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

from ._types import UserIdentityTypes, UserServiceMatrix
import logging
_logger = logging.getLogger(__name__)


# [dynamic] from .unified_separated_architecture import CognitiveSystem
inject_locals(globals(), "core.unified_separated_architecture", "CognitiveSystem")


class IdentityManager(BaseModule):
    """身份管理器 - 用户注册与验证"""

    def __init__(self, storage_path: str = "./data/users"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.id_to_user: Dict[str, UserIdentityTypes] = {}
        self.phone_to_id: Dict[str, str] = {}
        self.email_to_id: Dict[str, str] = {}

        self._load_all()

    def _hash_id(self, id_number: str) -> str:
        """哈希身份证号（不存明文）"""
        return hashlib.sha256(id_number.encode()).hexdigest()[:16]

    def register(self, id_card: str, phone: str, email: str, tier: str = "free") -> str:
        """注册用户：身份证 + 手机号 + 邮箱 绑定为唯一ID"""
        id_hash = self._hash_id(id_card)

        if phone in self.phone_to_id:
            existing_id = self.phone_to_id[phone]
            if self.id_to_user[existing_id].id_card_hash != id_hash:
                raise ValueError("手机号已被其他身份证绑定")

        if email in self.email_to_id:
            existing_id = self.email_to_id[email]
            if self.id_to_user[existing_id].id_card_hash != id_hash:
                raise ValueError("邮箱已被其他身份证绑定")

        user_id = str(uuid.uuid4())

        user = UserIdentityTypes(
            user_id=user_id,
            id_card_hash=id_hash,
            phone=phone,
            email=email,
            subscription_tier=tier
        )

        self.id_to_user[user_id] = user
        self.phone_to_id[phone] = user_id
        self.email_to_id[email] = user_id

        self._save_user(user)

        print(f"✅ 用户注册成功: {user_id[:8]}... (tier: {tier})")
        return user_id

    def verify(self, user_id: str, phone: str = None, email: str = None) -> bool:
        """验证用户身份"""
        if user_id not in self.id_to_user:
            return False

        user = self.id_to_user[user_id]

        if phone and user.phone != phone:
            return False

        if email and user.email != email:
            return False

        user.last_active = time.time()
        return True

    def _save_user(self, user: UserIdentityTypes):
        """保存用户数据"""
        user_file = self.storage_path / f"{user.user_id}.json"
        with open(user_file, 'w', encoding='utf-8') as f:
            json.dump(user.to_dict(), f, indent=2, ensure_ascii=False)

    def _load_all(self):
        """加载所有用户"""
        for user_file in self.storage_path.glob("*.json"):
            try:
                with open(user_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    user = UserIdentityTypes(
                        user_id=data['user_id'],
                        id_card_hash=data.get('id_card_hash', ''),
                        phone=data.get('phone', ''),
                        email=data.get('email', ''),
                        created_at=data['created_at'],
                        last_active=data['last_active'],
                        subscription_tier=data['subscription_tier']
                    )
                    self.id_to_user[user.user_id] = user
            except Exception as e:
                _logger.warning("_load_all 执行失败: %s", e)


class ServiceMatrixManager(BaseModule):
    """服务矩阵管理器 - 每个用户有独立的认知服务实例"""

    def __init__(self, identity_manager: IdentityManager, core_system: 'CoreCognitiveSystem'):
        self.identity = identity_manager
        self.core = core_system
        self.user_services: Dict[str, UserServiceMatrix] = {}

    def get_or_create_service(self, user_id: str) -> UserServiceMatrix:
        """获取或创建用户服务"""
        if user_id not in self.user_services:
            if user_id not in self.identity.id_to_user:
                raise ValueError(f"用户 {user_id[:8]}... 不存在")

            service = UserServiceMatrix(
                user_id=user_id,
                cognitive_system=self._create_user_cognitive_system(user_id)
            )

            self._load_user_data(service)
            self.user_services[user_id] = service
            print(f"🔧 为用户 {user_id[:8]}... 创建服务矩阵")

        return self.user_services[user_id]

    def _create_user_cognitive_system(self, user_id: str) -> CognitiveSystem:
        """创建用户专属认知系统"""
        user_storage = Path("./data/user_data") / user_id
        return CognitiveSystem(storage_path=str(user_storage))

    def _load_user_data(self, service: UserServiceMatrix):
        """加载用户私有数据"""
        user_path = Path("./data/user_data") / service.user_id

        weights_file = user_path / "private_weights.json"
        if weights_file.exists():
            with open(weights_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                service.private_weights = data

        knowledge_file = user_path / "private_knowledge.json"
        if knowledge_file.exists():
            with open(knowledge_file, 'r', encoding='utf-8') as f:
                service.private_knowledge = json.load(f)

    def _save_user_data(self, service: UserServiceMatrix):
        """保存用户私有数据"""
        user_path = Path("./data/user_data") / service.user_id
        user_path.mkdir(parents=True, exist_ok=True)

        with open(user_path / "private_knowledge.json", 'w', encoding='utf-8') as f:
            json.dump(service.private_knowledge, f, indent=2, ensure_ascii=False)

    def process(self, user_id: str, input_data: Dict) -> Dict:
        """处理用户请求"""
        service = self.get_or_create_service(user_id)

        service.request_count += 1
        service.last_request = time.time()

        result = service.cognitive_system.process(
            np.array(input_data.get('observation', np.random.randn(256)))
        )

        service.total_tokens += len(str(result))
        service.personalization_level = self._compute_personalization(service)

        if input_data.get('new_concept'):
            service.private_knowledge[input_data['new_concept']] = {
                'learned_at': time.time(),
                'confidence': input_data.get('reward', 0.5)
            }
            self._save_user_data(service)

        return {
            'user_id': user_id[:8] + '...',
            'result': result,
            'personalization': service.personalization_level,
            'usage': {
                'requests': service.request_count,
                'tokens': service.total_tokens
            }
        }

    def _compute_personalization(self, service: UserServiceMatrix) -> float:
        """计算用户个性化程度"""
        knowledge_count = len(service.private_knowledge)
        experience_count = len(service.private_experience)
        return min(1.0, knowledge_count * 0.01 + experience_count * 0.001)


class FederatedOptimizer(BaseModule):
    """联邦优化器 - 汇总所有用户数据，优化核心模型"""

    def __init__(self, core_system: 'CoreCognitiveSystem'):
        self.core = core_system
        self.round = 0
        self.client_updates: List[Dict] = []
        self.privacy_epsilon = 0.1

    def collect_user_update(self, user_id: str, update: Dict):
        """收集用户更新"""
        self.client_updates.append({
            'user_id': user_id,
            'weights': update.get('weights', {}),
            'knowledge': update.get('knowledge', {}),
            'performance': update.get('performance', 0.5),
            'timestamp': time.time()
        })

    def federated_aggregation(self) -> Dict:
        """联邦聚合"""
        if not self.client_updates:
            return {'message': '无用户更新'}

        total_weight = 0
        aggregated_weights: Dict[str, np.ndarray] = {}
        aggregated_knowledge: Dict[str, Any] = {}
        knowledge_votes: Dict[str, int] = {}

        for update in self.client_updates:
            weight = update['performance']
            total_weight += weight

            for w_name, w_value in update.get('weights', {}).items():
                if isinstance(w_value, np.ndarray):
                    if w_name not in aggregated_weights:
                        aggregated_weights[w_name] = w_value * weight
                    else:
                        aggregated_weights[w_name] += w_value * weight

            for concept, data in update.get('knowledge', {}).items():
                if concept not in knowledge_votes:
                    knowledge_votes[concept] = 0
                knowledge_votes[concept] += 1

                if concept not in aggregated_knowledge:
                    aggregated_knowledge[concept] = data

        if total_weight > 0:
            for w_name in aggregated_weights:
                aggregated_weights[w_name] /= total_weight

        aggregated_weights = self._add_noise(aggregated_weights)

        self.core.update_from_federation(aggregated_weights, aggregated_knowledge)

        self.round += 1
        updates_count = len(self.client_updates)
        self.client_updates = []

        print(f"🔄 联邦聚合完成 | 轮次: {self.round} | 参与用户: {updates_count}")

        return {
            'round': self.round,
            'participants': updates_count,
            'weights_updated': list(aggregated_weights.keys()),
            'knowledge_added': len(aggregated_knowledge)
        }

    def _add_noise(self, weights: Dict) -> Dict:
        """添加差分隐私噪声"""
        for w_name in weights:
            if isinstance(weights[w_name], np.ndarray):
                noise = np.random.laplace(
                    0,
                    1.0 / self.privacy_epsilon,
                    weights[w_name].shape
                )
                weights[w_name] = weights[w_name] + noise
        return weights


class CoreCognitiveSystem(BaseModule):
    """核心认知系统 - 被所有用户共享的基础模型"""

    def __init__(self):
        self.core_weights: Dict[str, np.ndarray] = {}
        self.core_knowledge: Dict[str, Any] = {}
        self.version = "1.0.0"
        self.last_federation = time.time()

        self.evolution_metrics = {
            'performance': 0.0,
            'knowledge_size': 0,
            'users_served': 0,
            'federation_rounds': 0
        }

    def update_from_federation(self, weights: Dict, knowledge: Dict):
        """从联邦聚合更新核心模型"""
        for w_name, w_value in weights.items():
            if w_name in self.core_weights and isinstance(w_value, np.ndarray):
                self.core_weights[w_name] = 0.7 * self.core_weights[w_name] + 0.3 * w_value
            else:
                self.core_weights[w_name] = w_value

        self.core_knowledge.update(knowledge)

        self.evolution_metrics['knowledge_size'] = len(self.core_knowledge)
        self.evolution_metrics['federation_rounds'] += 1

    def get_base_model(self, user_id: str) -> Dict:
        """获取基础模型"""
        return {
            'weights': {k: v for k, v in self.core_weights.items() if isinstance(v, np.ndarray)},
            'knowledge': self.core_knowledge.copy(),
            'version': self.version
        }

    def get_evolution_metrics(self) -> Dict:
        """获取演化指标"""
        return self.evolution_metrics


class CommercialCognitiveSystem(BaseModule):
    """商业化认知系统 - 多租户 + 联邦学习 + 持续进化"""

    def __init__(self):
        self.core = CoreCognitiveSystem()
        self.identity = IdentityManager()
        self.service_matrix = ServiceMatrixManager(self.identity, self.core)
        self.federated = FederatedOptimizer(self.core)

        self.running = False
        self.federation_interval = 3600

        print("🏢 商业化认知系统初始化完成")
        print(f"   联邦聚合间隔: {self.federation_interval // 60} 分钟")

    def register_user(self, id_card: str, phone: str, email: str, tier: str = "free") -> str:
        """注册用户"""
        return self.identity.register(id_card, phone, email, tier)

    def process(self, user_id: str, input_data: Dict) -> Dict:
        """处理用户请求"""
        if user_id not in self.identity.id_to_user:
            return {'error': '用户不存在'}

        result = self.service_matrix.process(user_id, input_data)

        self.core.evolution_metrics['users_served'] = len(self.identity.id_to_user)

        return result

    def collect_user_contribution(self, user_id: str, contribution: Dict):
        """收集用户贡献"""
        self.federated.collect_user_update(user_id, contribution)

    def federated_aggregation(self) -> Dict:
        """触发联邦聚合"""
        return self.federated.federated_aggregation()

    def get_system_status(self) -> Dict:
        """获取系统状态"""
        return {
            'users': len(self.identity.id_to_user),
            'active_services': len(self.service_matrix.user_services),
            'core_version': self.core.version,
            'core_knowledge_size': len(self.core.core_knowledge),
            'federation_round': self.federated.round,
            'evolution_metrics': self.core.get_evolution_metrics()
        }

    def start(self):
        """启动系统（后台联邦聚合）"""
        self.running = True

        def federated_loop():
            while self.running:
                time.sleep(self.federation_interval)
                if self.running:
                    self.federated_aggregation()
                    print(f"📊 系统状态: {self.get_system_status()}")

        thread = threading.Thread(target=federated_loop, daemon=True)
        thread.start()

        print("✅ 系统已启动，联邦学习后台运行中")


def demo_commercial_system():
    """演示商业化系统"""
    print("=" * 70)
    print("🏢 商业化认知系统 - 多租户 + 联邦学习 + 持续进化")
    print("=" * 70)

    system = CommercialCognitiveSystem()

    print("\n📝 用户注册:")
    user1 = system.register_user("110101199001011234", "13800000001", "user1@example.com", "pro")
    user2 = system.register_user("110101199001015678", "13800000002", "user2@example.com", "free")

    print("\n🎨 用户使用:")
    for i in range(5):
        result1 = system.process(user1, {
            'observation': np.random.randn(256),
            'action': 'draw',
            'concept': '苹果',
            'new_concept': f'苹果_{i}',
            'reward': 0.8
        })
        print(f"   用户1 第{i+1}次: 个性化={result1['personalization']:.3f}")

        result2 = system.process(user2, {
            'observation': np.random.randn(256),
            'action': 'draw',
            'concept': '猫',
            'new_concept': f'猫_{i}',
            'reward': 0.6
        })
        print(f"   用户2 第{i+1}次: 个性化={result2['personalization']:.3f}")

        if i % 3 == 0:
            system.collect_user_contribution(user1, {
                'performance': 0.8,
                'knowledge': {f'新概念_{i}': {'data': 'value'}}
            })
            system.collect_user_contribution(user2, {
                'performance': 0.6,
                'knowledge': {f'另一个概念_{i}': {'data': 'value'}}
            })

    print("\n🔄 联邦聚合:")
    result = system.federated_aggregation()
    print(f"   聚合结果: {result}")

    print("\n📊 系统状态:")
    print(json.dumps(system.get_system_status(), indent=2, default=str))

    print("\n" + "=" * 70)
    print("✅ 演示完成！")
    print("=" * 70)


if __name__ == "__main__":
    demo_commercial_system()
