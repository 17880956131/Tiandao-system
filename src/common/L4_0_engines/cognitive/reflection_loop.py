# -*- coding: utf-8 -*-
"""
失败反思闭环（Reflexion 式，bandit-lite）— Phase 10-补丁 P0-3

参考 Reflexion（语言强化学习：行动→评估→反思→记忆）：
  失败 → 分类 → 经验条目回写 → 动作抑制表（bandit-lite），
  下次同类目标避免重复失败动作，改选白名单内备选。

不新建训练框架（L16）：经验缓冲 + 抑制表 + jsonl 落盘（可审计）。
L8：反思循环不可用 → 不影响主循环（调用方 try 捕获 / suppressed 返回 False）。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import hashlib

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ReflectionLoop")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

_DEFAULT_CONFIG_PATH = os.path.join(
    _PROJECT_ROOT, "configs", "cognitive", "reflection_loop.yaml",
)

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("reflection_loop", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("reflection_loop 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("reflection_loop", {}) or {})
    except Exception as e:
        logger.warning("反思闭环配置加载失败（用缺省）: %s", e)
    return {}


class ReflectionLoop(BaseSingleton):
    """失败反思闭环（单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.max_notes = int(cfg.get("max_notes", 200))
        self.suppress_ttl_s = float(cfg.get("suppress_ttl_s", 600))
        notes_path = cfg.get("notes_path", "data/cache/reflection_notes.jsonl")
        self.notes_path = (notes_path if os.path.isabs(notes_path)
                           else os.path.join(_PROJECT_ROOT, notes_path))
        self._categories: Dict[str, List[str]] = dict(cfg.get("categories", {}) or {})
        if not self.enabled:
            self.failed_reason = "reflection_loop.enabled=false（L8 降级）"
            logger.warning("反思闭环未启用（配置关闭）")
            return
        self._notes: List[Dict[str, Any]] = []
        self._suppress: Dict[tuple, float] = {}  # (goal, action) -> expire_at
        self._call_stats: Dict[str, int] = {
            "reflect": 0, "recorded": 0, "suppressed": 0, "suggest": 0,
            "success_recorded": 0,  # [P86-R1] 成功经验沉淀次数
        }
        self._load_notes()
        self.ok = True
        logger.info("反思闭环激活: 抑制 %.0fs, 缓冲 %d 条",
                    self.suppress_ttl_s, len(self._notes))

    # ── 经验持久化（可审计落盘） ──

    # [P0-5 证据链] 稳定标识：同一条经验落盘/重载 id 一致
    @staticmethod
    def _gen_note_id(note: Dict[str, Any]) -> str:
        key = f'{note.get("time", "")}|{note.get("goal", "")}|{note.get("action", "")}'
        return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]

    def _load_notes(self) -> None:
        try:
            if os.path.exists(self.notes_path):
                with open(self.notes_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                note = json.loads(line)
                                # [P0-5 兼容] 旧 jsonl 无 note_id → 按字段生成补发
                                if "note_id" not in note or not note.get("note_id"):
                                    note["note_id"] = self._gen_note_id(note)
                                self._notes.append(note)
                            except json.JSONDecodeError as e:
                                logger.warning("_load_notes 执行失败: %s", e)
                                continue
                self._notes = self._notes[-self.max_notes:]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("反思经验加载失败(继续): %s", e)

    def _append_note(self, note: Dict[str, Any]) -> None:
        # [P0-5 证据链] 落盘前注入 note_id（幂等：已存在不覆盖）
        note.setdefault("note_id", self._gen_note_id(note))
        self._notes.append(note)
        if len(self._notes) > self.max_notes:
            self._notes = self._notes[-self.max_notes:]
        try:
            os.makedirs(os.path.dirname(self.notes_path), exist_ok=True)
            with open(self.notes_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(note, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("反思经验落盘失败(继续): %s", e)

    def get_note(self, note_id: str) -> Optional[Dict[str, Any]]:
        """[P0-5 证据链] 按 note_id 钻取原始经验（白盒可溯源）"""
        if not self.ok:
            return None
        for n in self._notes:
            if n.get("note_id") == note_id:
                return dict(n)
        return None

    def _note_error_full(self, result: Dict[str, Any]) -> str:
        """[P0-5 证据链] 完整 error 保留（上限 5000 字符，超限截断并标记 truncated）"""
        err = str(result.get("error") or "")[:5000]
        if len(err) >= 5000:
            self._call_stats["error_truncated"] = self._call_stats.get("error_truncated", 0) + 1
        return err

    # ── 失败分类 ──

    def _classify(self, result: Dict[str, Any]) -> str:
        """结果 → 分类名；成功且有实质变化 → 空串（不反思）"""
        ok = bool(result.get("ok"))
        text = str(result.get("error") or "")
        if ok:
            changed = bool(result.get("env_changed"))
            vision = result.get("vision") is not None
            if not (changed or vision):
                return "no_change"  # 执行成功但无实质变化
            return ""
        for cat, patterns in self._categories.items():
            for p in patterns:
                if p in text:
                    return cat
        return "execution_error"

    # ── 反思入口 ──

    def reflect(self, goal: str, action: str,
                result: Any) -> Optional[Dict[str, Any]]:
        """失败 → 分类 → 经验回写 → 动作抑制（成功不记失败，避免噪音）

        [P86-R1] 外部任务结果信号接入：成功且有实质变化（env_changed/vision）
        → 成功经验结构化文本沉淀进自生成语料池（source="task_success"），
        低比例回流训练——模型同时从失败（附加监督）与成功（自生成池）学习。
        """
        if not self.ok or not isinstance(result, dict):
            return None
        self._call_stats["reflect"] += 1
        category = self._classify(result)
        if not category:
            # 成功且有实质变化 → 成功经验回流（沉淀进自生成池）
            if self._record_success(goal, action, result):
                self._call_stats["success_recorded"] += 1
            return None
        note = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "goal": goal, "action": action,
            "category": category,
            "error": self._note_error_full(result),
        }
        self._append_note(note)
        # 动作抑制：同 (goal, action) 在 TTL 内避免再选
        self._suppress[(goal, action)] = time.time() + self.suppress_ttl_s
        # 抑制表上限保护（防无限增长）
        if len(self._suppress) > 500:
            now = time.time()
            self._suppress = {k: v for k, v in self._suppress.items() if v > now}
        self._call_stats["recorded"] += 1
        return note

    # [P86-R1] 成功经验回流

    def _record_success(self, goal: str, action: str,
                        result: Dict[str, Any]) -> bool:
        """成功任务经验 → 结构化文本 → 沉淀进自生成语料池

        仅在任务成功且有实质变化（env_changed/vision）时沉淀（与 _classify
        判定一致），避免"执行成功但无变化"的噪音。L8：任何失败只降级不阻塞。
        """
        try:
            changed = bool(result.get("env_changed")) or result.get("vision") is not None
            if not changed:
                return False
            # [自然选择目标函数涌现专项] 外部任务成功效用信号
            try:
                from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
                UtilitySignal.get_instance().record(1.0, source="task_success")
            except Exception as e:  # noqa: BLE001 — L8 效用聚合失败不影响
                logger.warning("_record_success 执行失败: %s", e)
            goal_c = " ".join(str(goal or "?").split())[:80]
            action_c = " ".join(str(action or "?").split())[:80]
            text = f"任务成功:目标:{goal_c} 动作:{action_c} 结果:完成"
            from common.L4_0_engines.cognitive.self_generated_corpus import (
                SelfGeneratedCorpus)
            sg = SelfGeneratedCorpus.get_instance()
            if sg is None or not sg.ok:
                return False
            # [P87] context=goal：成功经验沉淀为 (目标→成功文本) 配对样本
            return bool(sg.add(text, source_ctx="task_success", context=goal))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("成功经验沉淀失败(跳过): %s", str(e)[:80])
            return False

    def suppressed(self, goal: str, action: str) -> bool:
        if not self.ok:
            return False
        expire = self._suppress.get((goal, action), 0.0)
        if expire <= time.time():
            return False
        self._call_stats["suppressed"] += 1
        return True

    def suggest(self, goal: str, actions: List[str]) -> Optional[str]:
        """给定候选 → 返回首个未抑制项（避免连续失败）；全抑制 → None"""
        if not self.ok or not actions:
            return None
        self._call_stats["suggest"] += 1
        for a in actions:
            if not self.suppressed(goal, a):
                return a
        return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        now = time.time()
        notes_with_id = sum(1 for n in self._notes if n.get("note_id"))
        return {
            "module": "ReflectionLoop (Phase 10-补丁 P0-3)",
            "ok": self.ok,
            "enabled": self.enabled,
            "suppress_ttl_s": self.suppress_ttl_s,
            "notes_count": len(self._notes),
            "notes_path": self.notes_path,
            "evidence": {
                "note_id_coverage": notes_with_id,
                "error_full_kept": sum(1 for n in self._notes
                                       if n.get("error") and len(str(n.get("error"))) > 120),
                "error_truncated": self._call_stats.get("error_truncated", 0),
            },
            "suppress_table": {
                f"{k[0]}:{k[1]}": round(v - now, 0)
                for k, v in list(self._suppress.items())[-20:]
            },
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["ReflectionLoop"]

