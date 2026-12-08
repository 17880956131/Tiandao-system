from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class UserIdentityTypes:
    user_id: str
    id_card_hash: str
    phone: str
    email: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    subscription_tier: str = "free"

    def to_dict(self) -> Dict[str, Any]:
        return {
            'user_id': self.user_id,
            'id_card_hash': self.id_card_hash,
            'created_at': self.created_at,
            'last_active': self.last_active,
            'subscription_tier': self.subscription_tier
        }


@dataclass
class UserServiceMatrix:
    user_id: str
    cognitive_system: Any = None
    private_weights: Dict = field(default_factory=dict)
    private_knowledge: Dict = field(default_factory=dict)
    private_experience: List = field(default_factory=list)
    request_count: int = 0
    total_tokens: int = 0
    last_request: float = field(default_factory=time.time)
    evolution_score: float = 0.0
    personalization_level: float = 0.0
