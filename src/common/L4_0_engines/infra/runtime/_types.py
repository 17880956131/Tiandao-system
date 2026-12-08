from __future__ import annotations
from dataclasses import dataclass


@dataclass
class ResourceHandle:
    resource: str
    exclusive: bool = True
    token_id: int = 0

    def __hash__(self):
        return hash((self.resource, self.token_id))
