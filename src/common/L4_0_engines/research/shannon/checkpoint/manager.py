# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""Shannon Checkpoint Manager — 崩溃安全状态管理

Shannon (Keygraph) 设计:
  - 每步前: git add + commit checkpoint
  - 失败后: git reset --hard HEAD~1 (rollback)
  - 跨 worker 恢复: 终止旧 workflow, 验证 URL 一致, resumeState

Tiandao 适配:
  - checkpoint: 保存完整状态快照
  - rollback: 恢复到上一个 checkpoint
  - resume: 从保存的状态继续
"""
import hashlib
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional


class ShannonCheckpointMgr(BaseModule):
    """Shannon Git checkpoint — 崩溃安全状态管理"""

    def __init__(self, state_dir: str = None):
        self._state_dir = state_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "checkpoints"
        )
        os.makedirs(self._state_dir, exist_ok=True)
        self._checkpoints: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def checkpoint(self, agent_name: str, state: dict) -> int:
        """Shannon checkpoint — 保存当前状态

        Returns: checkpoint ID
        """
        with self._lock:
            checkpoint_id = len(self._checkpoints) + 1
            snapshot = {
                "id": checkpoint_id,
                "agent": agent_name,
                "state": state,
                "timestamp": time.time(),
                "hash": self._hash_state(state),
            }
            self._checkpoints.append(snapshot)

            self._save_snapshot(checkpoint_id, snapshot)

            return checkpoint_id

    def rollback(self) -> Optional[Dict[str, Any]]:
        """Shannon rollback — 恢复到上一个checkpoint"""
        with self._lock:
            if not self._checkpoints:
                return None

            self._checkpoints.pop()
            if not self._checkpoints:
                return None

            return self._checkpoints[-1]

    def resume(self, agent_name: str) -> Optional[Dict[str, Any]]:
        """Shannon resume — 恢复最后匹配的checkpoint"""
        with self._lock:
            for checkpoint in reversed(self._checkpoints):
                if checkpoint["agent"] == agent_name:
                    return checkpoint
            return None

    def get_last_checkpoint(self) -> Optional[Dict[str, Any]]:
        return self._checkpoints[-1] if self._checkpoints else None

    def get_checkpoint_by_agent(self, agent_name: str) -> List[Dict[str, Any]]:
        return [c for c in self._checkpoints if c["agent"] == agent_name]

    def clear(self):
        with self._lock:
            self._checkpoints.clear()
            for f in os.listdir(self._state_dir):
                if f.endswith('.json'):
                    os.remove(os.path.join(self._state_dir, f))

    def _save_snapshot(self, cid: int, snapshot: dict):
        path = os.path.join(self._state_dir, f"checkpoint_{cid:04d}.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _hash_state(state: dict) -> str:
        return hashlib.md5(json.dumps(state, sort_keys=True).encode()).hexdigest()[:12]

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "checkpoints": len(self._checkpoints),
            "state_dir": self._state_dir,
            "last_agent": self._checkpoints[-1]["agent"] if self._checkpoints else None,
        }
