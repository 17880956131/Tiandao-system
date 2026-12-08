"""用户画像管理器 — MetaPact USER.md + MEMORY.md 设计内化 边聊边收集用户偏好，结构化持久化"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import json, os, logging, threading, time
from typing import Any, Dict, List, Optional
from pathlib import Path

_logger = get_logger("user_profile")


class UserProfileManager(BaseModule):
    """用户画像收集器 — 边聊边补、永不覆盖"""

    def __init__(self, profile_dir: Optional[str] = None):
        if profile_dir is None:
            profile_dir = "data/heartbeat"
        self._dir = Path(profile_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "user_profile.json"
        self._memory_path = self._dir / "user_memory.md"
        self._lock = threading.RLock()
        self._profile: Dict[str, Any] = {}
        self._preferences: Dict[str, List[str]] = {}
        self._facts: Dict[str, str] = {}
        self._conversation_topics: Dict[str, int] = {}
        self._daily_logs: Dict[str, list] = {}
        self._memories: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        try:
            if self._path.exists():
                with open(self._path, encoding="utf-8") as f:
                    data = json.load(f)
                self._profile = data.get("profile", {})
                self._preferences = data.get("preferences", {})
                self._facts = data.get("facts", {})
                self._conversation_topics = data.get("topics", {})
                self._memories = data.get("memories", [])[-50:]
                _logger.debug("画像加载: %d偏好 %d事实 %d记忆",
                            len(self._preferences), len(self._facts), len(self._memories))
        except Exception as e:
            _logger.warning("_load 执行失败: %s", e)

    def _save(self):
        try:
            with self._path.open("w", encoding="utf-8") as f:
                json.dump({
                    "profile": self._profile,
                    "preferences": self._preferences,
                    "facts": self._facts,
                    "topics": self._conversation_topics,
                    "memories": self._memories,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            _logger.warning("_save 执行失败: %s", e)

    # ── 核心交互 ──

    def on_interaction(self, text: str, sentiment: float = 0.0,
                       topic: str = "conversation") -> Dict[str, Any]:
        """每次用户交互时调用 — 自动提取偏好 + 记忆"""
        with self._lock:
            today = time.strftime("%Y-%m-%d")
            self._conversation_topics[topic] = self._conversation_topics.get(topic, 0) + 1

            entry = {
                "date": today,
                "time": time.strftime("%H:%M:%S"),
                "snippet": text[:200],
                "sentiment": round(sentiment, 2),
                "topic": topic,
            }
            self._memories.append(entry)
            if len(self._memories) > 200:
                self._memories = self._memories[-200:]

            self._auto_extract_preferences(text)

            self._save()
            return self.get_summary()

    def record_fact(self, key: str, value: str):
        """记录一个用户事实"""
        with self._lock:
            self._facts[key] = value
            self._memories.append({
                "type": "fact", "key": key, "value": value,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            self._save()

    def record_preference(self, category: str, value: str):
        """记录一个偏好"""
        with self._lock:
            if category not in self._preferences:
                self._preferences[category] = []
            if value not in self._preferences[category]:
                self._preferences[category].append(value)

    def _auto_extract_preferences(self, text: str):
        """从文本中自动提取偏好关键词"""
        patterns = {
            "音乐": ["喜欢听", "爱听", "听歌", "音乐", "歌曲", "歌手", "rap", "摇滚", "爵士", "古典", "电音"],
            "食物": ["喜欢吃", "爱吃", "好吃", "美食", "甜品", "火锅", "烧烤", "面", "饭"],
            "游戏": ["玩游戏", "打游戏", "手游", "端游", "switch", "ps5", "steam", "原神", "王者"],
            "运动": ["跑步", "健身", "打球", "游泳", "瑜伽", "骑车", "运动"],
            "阅读": ["看书", "读书", "小说", "阅读", "文章", "博客"],
            "电影": ["看电影", "电影", "剧", "综艺", "动漫", "番"],
            "作息": ["睡觉", "起床", "熬夜", "午休", "上班", "下班", "加班"],
        }
        for category, keywords in patterns.items():
            for kw in keywords:
                if kw in text:
                    self.record_preference(category, kw)
                    break

    # ── 查询 ──

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "profile": dict(self._profile),
                "preferences": dict(self._preferences),
                "fact_count": len(self._facts),
                "memory_count": len(self._memories),
                "top_topics": sorted(self._conversation_topics.items(),
                                     key=lambda x: x[1], reverse=True)[:5],
                "last_memories": [
                    m for m in self._memories[-5:]
                ],
            }

    def get_preference_string(self) -> str:
        """生成用户偏好的 Markdown 字符串"""
        lines = []
        for cat, vals in sorted(self._preferences.items()):
            lines.append(f"- {cat}: {', '.join(vals[:5])}")
        return "\n".join(lines) if lines else "暂无偏好记录"

    def get_recent_context(self, count: int = 5) -> str:
        """获取最近交互上下文"""
        recent = self._memories[-count:]
        return "\n".join(
            f"[{m.get('date', '?')} {m.get('time', '')}] {m.get('snippet', '')[:100]}"
            for m in recent
        )

    def get_topic_stats(self) -> List[tuple]:
        return sorted(self._conversation_topics.items(),
                      key=lambda x: x[1], reverse=True)

    def to_consciousness_signal(self) -> Dict[str, float]:
        """将用户画像转为意识信号注入认知矩阵"""
        total_interactions = max(1, len(self._memories))
        preference_richness = min(1.0, len(self._preferences) / 20)
        recent_activity = sum(1 for m in self._memories[-10:]
                             if m.get("sentiment", 0) > 0) / 10
        return {
            "user_preference_richness": preference_richness,
            "user_recent_activity": recent_activity,
            "user_fact_count": len(self._facts),
            "user_total_interactions": total_interactions,
        }


user_profile_manager = UserProfileManager()
