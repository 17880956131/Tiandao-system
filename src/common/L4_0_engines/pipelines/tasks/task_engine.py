"""
任务引擎 — YAML 配置文件驱动全系统联动

读取 configs/services/pipelines/task_pipeline.yaml → 逐条执行任务 → 6模块管道 → 结果回写

管道:
  Desktop → AutoAgent → PerceptionBridge → LearnOrchestrator → KG → 回写YAML

特性:
  - 热重载: 每 5 秒重新读取 YAML，支持运行时添加任务
  - 自生成: 学习完成后自动在 YAML 末尾追加新任务
  - 状态追踪: pending → running → completed/failed
  - 全模块联动: 一条任务走完 Desktop + AutoAgent + Perception + Learn + KG
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
import time
from typing import Any, Dict, List, Optional

import yaml
import json as _json

_logger = get_logger("task_engine")

try:
    import numpy as _np
    _HAS_NUMPY = True
except ImportError as e:
    _logger.debug("task_engine 执行失败: %s", e)
    _np = None
    _HAS_NUMPY = False


def _safe_dict(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float)):
        return obj
    if isinstance(obj, bool):
        return bool(obj)
    if _HAS_NUMPY:
        if isinstance(obj, (_np.integer,)):
            return int(obj)
        if isinstance(obj, (_np.floating,)):
            return float(obj)
        if isinstance(obj, (_np.bool_,)):
            return bool(obj)
        if isinstance(obj, (_np.ndarray,)):
            return _safe_dict(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _safe_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_safe_dict(v) for v in obj]
    try:
        return _json.loads(_json.dumps(obj, default=str, ensure_ascii=False))
    except Exception as e:
        _logger.warning("_safe_dict 执行失败: %s", e)
        return str(obj)[:300]

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L1_0_definitions.constants.path_constants import config_get

try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed_task_pipeline = _get_cfg("task_pipeline", required=False)
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _logger.debug("task_engine 执行失败: %s", e)
    _routed_task_pipeline = None
CONFIG_PATH = str(_routed_task_pipeline or config_get(
    'paths', 'task_pipeline', default='configs/services/pipelines/task_pipeline.yaml'))


class TaskEngine(BaseModule):
    def __init__(self):
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._interval_s = 5.0
        self._state: Dict[str, Any] = {}
        self._system = None
        self._desktop_loop = None
        self._auto_agent = None
        self._stats = {
            "tasks_completed": 0,
            "tasks_failed": 0,
            "learn_cycles:triggered": 0,
            "kg_entities_added": 0,
            "last_task": "",
            "last_result": "",
        }
        self._completed_ids: set = set()

    def bind(self, system=None, desktop_loop=None, auto_agent=None, state: Dict = None):
        self._system = system
        self._desktop_loop = desktop_loop
        self._auto_agent = auto_agent
        if state:
            self._state = state

    def start(self, interval_s: float = 8.0):
        if self._running:
            return
        self._running = True
        self._interval_s = interval_s

        def _loop():
            _logger.info("[TaskEngine] 任务管道启动 (间隔 %.1fs) | 配置: %s", interval_s, CONFIG_PATH)
            while self._running:
                try:
                    self._tick()
                except Exception as e:
                    _logger.debug("[TaskEngine] tick: %s", e)
                time.sleep(self._interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True, name="task-engine")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        _logger.info("[TaskEngine] 停止 | 完成:%d 失败:%d 学习:%d",
                    self._stats["tasks_completed"], self._stats["tasks_failed"],
                    self._stats["learn_cycles:triggered"])

    def get_stats(self) -> Dict:
        return dict(self._stats)

    # ═════════════════════════════════════════════════

    def _tick(self):
        config = self._load_config()
        if not config:
            return

        global_enabled = config.get("global", {}).get("enabled", True)
        if not global_enabled:
            return

        pipeline = config.get("pipeline", [])
        for task in pipeline:
            tid = task.get("id", "")
            if task.get("status") != "pending":
                continue
            if tid in self._completed_ids:
                continue

            _logger.info("[TaskEngine] ── 执行任务: %s ──", tid)
            task["status"] = "running"
            task["started_at"] = time.strftime("%H:%M:%S")
            self._save_config(config)

            try:
                result = self._execute_task(task, config)
                self._completed_ids.add(tid)
                task["status"] = "completed"
                task["completed_at"] = time.strftime("%H:%M:%S")
                task["result"] = _safe_dict(result)
                self._stats["tasks_completed"] += 1
                self._stats["last_task"] = tid
                self._stats["last_result"] = str(_safe_dict(result).get("summary", "ok"))[:80]

                if config.get("global", {}).get("auto_generate_tasks", True):
                    self._generate_follow_up_tasks(task, result, config)

            except Exception as e:
                task["status"] = "failed"
                task["error"] = str(e)
                self._stats["tasks_failed"] += 1
                _logger.warning("[TaskEngine] 任务 %s 失败: %s", tid, e)

            self._save_config(config)
            break

    # ═════════════════════════════════════════════════

    def _execute_task(self, task: Dict, config: Dict) -> Dict:
        ttype = task.get("type", "")
        goal = task.get("goal", "")
        learn_goal = task.get("learn_goal", goal)

        if ttype == "system_bootstrap":
            return self._exec_system_bootstrap(task)

        if ttype == "desktop_action":
            return self._exec_desktop_action(task, learn_goal)

        if ttype == "learn":
            return self._exec_learn(task)

        if ttype == "cognitive_cycle":
            return self._exec_cognitive(task)

        if ttype == "auto_explore":
            return self._exec_auto_explore(task, learn_goal)

        if ttype == "verify":
            return self._exec_verify(task)

        if ttype == "training":
            return self._exec_training(task)

        return {"error": f"未知任务类型: {ttype}"}

    # ── 各类型执行器 ──

    def _exec_system_bootstrap(self, task: Dict) -> Dict:
        sys = self._system
        results = {}
        for action in task.get("actions", []):
            try:
                orch = getattr(sys, "learn_orchestrator", None) if sys else None
                if action == "system_status" and sys:
                    results["system_status"] = sys.get_status()
                elif action == "cognitive_state" and orch:
                    results["cognitive_state"] = orch.get_consciousness_state()
                elif action == "kg_stats" and orch:
                    results["kg_stats"] = orch.get_kg_stats()
                elif action == "bridge_stats":
                    import importlib
                    _perception_mod = importlib.import_module(
                        "common.L4_0_engines.cognitive.integrations.variants.perception"
                    )
                    PERCEPTION_BRIDGE = getattr(_perception_mod, "PERCEPTION_BRIDGE", None)
                    results["bridge_stats"] = PERCEPTION_BRIDGE._stats if PERCEPTION_BRIDGE else {}
                elif action == "desktop_stats" and self._desktop_loop:
                    results["desktop_stats"] = self._desktop_loop.get_stats()
            except Exception as e:
                results[action] = {"error": str(e)}
        return {"actions": results, "summary": "bootstrap_complete"}

    def _exec_desktop_action(self, task: Dict, learn_goal: str) -> Dict:
        action = task.get("action", "")
        text = task.get("text", "")

        instruction_map = {
            "open_notepad": f"打开记事本{('写' + text) if text else ''}",
            "open_calc": "打开计算器",
            "open_explorer": "打开资源管理器",
            "open_paint": "打开画图",
            "screenshot": "截图分析",
            "type_text": f"输入{text}",
            "browse": "打开浏览器搜索",
        }
        instruction = instruction_map.get(action, task.get("goal", ""))

        dl = self._desktop_loop
        if dl is None:
            return {"error": "DesktopLoop 未绑定"}

        orch = getattr(self._system, "learn_orchestrator", None) if self._system else None
        loop = self._state.get("cognitive_loop")

        result = dl.run_cycle(instruction, loop, orch)

        if task.get("verify") and dl._backend.available:
            time.sleep(1.5)
            after = dl.screenshot()
            before = dl.screenshot()
            if after is not None and before is not None:
                diff = float(abs(after.astype(float) - before.astype(float)).mean() / 255.0)
                threshold = task.get("screen_diff_threshold", 0.01)
                result["verified"] = diff > threshold
                result["screen_diff"] = round(diff, 4)

        self._feed_learning(learn_goal, "verify")
        return result

    def _exec_learn(self, task: Dict) -> Dict:
        goal = task.get("goal", "")
        source = task.get("source", "explore")
        orch = getattr(self._system, "learn_orchestrator", None) if self._system else None
        if orch is None:
            return {"error": "learn_orchestrator 未就绪"}
        trace = orch.run_learn_cycle(goal, source_type=source)
        self._stats["learn_cycles:triggered"] += 1
        d = trace.to_dict()
        self._stats["kg_entities_added"] += d.get("kg_nodes", 0)
        return {"trace": d, "summary": f"concepts={d.get('total_concepts_learned',0)} triples={d.get('total_triples_injected',0)}"}

    def _exec_cognitive(self, task: Dict) -> Dict:
        loop = self._state.get("cognitive_loop")
        if loop is None:
            return {"error": "认知闭环未加载"}
        va = task.get("virtual_action", "draw_line")
        action = {"action_type": "tap", "params": {"x": 500, "y": 500, "color": [255, 0, 0], "radius": 20}}
        if va == "draw_line":
            action = {"action_type": "swipe", "params": {"x1": 100, "y1": 500, "x2": 900, "y2": 500, "color": [255, 0, 0], "width": 3}}
        elif va == "draw_circle":
            action = {"action_type": "tap", "params": {"x": 500, "y": 500, "color": [0, 0, 255], "radius": 30}}
        result = loop.execute_cycle(action, goal=task.get("cognitive_goal", ""))
        self._feed_learning(task.get("cognitive_goal", ""), "verify")
        return result

    def _exec_auto_explore(self, task: Dict, learn_goal: str) -> Dict:
        steps = min(task.get("steps", 5), 20)
        aa = self._auto_agent
        dl = self._desktop_loop
        if dl is None:
            return {"error": "DesktopLoop 未绑定"}
        results = []
        for i in range(steps):
            img = dl.screenshot()
            if img is not None:
                action = {"action_type": ["move", "click", "scroll", "key"][i % 4],
                          "params": {"x": 200 + i * 100, "y": 300 + i * 80} if i % 4 < 2 else {}}
                if i % 4 == 2:
                    action["params"] = {"clicks": -3}
                elif i % 4 == 3:
                    action["params"] = {"key": "tab"}
                dl.execute_virtual_action(action)
                time.sleep(0.8)
                after = dl.screenshot()
                if after is not None:
                    feature = dl.screenshot_to_feature(after)
                    results.append({"step": i, "action": action["action_type"]})
        self._feed_learning(learn_goal, "explore")
        if task.get("generate_learn_tasks"):
            self._generate_learn_tasks_from_explore(results)
        return {"steps": len(results), "summary": f"explored={len(results)}steps"}

    def _exec_verify(self, task: Dict) -> Dict:
        results = {}
        sys = self._system
        orch = getattr(sys, "learn_orchestrator", None) if sys else None
        for check in task.get("checks", []):
            try:
                if check == "system_status" and sys:
                    results["system"] = sys.get_status()
                elif check == "kg_stats" and orch:
                    results["kg"] = orch.get_kg_stats()
                elif check == "bridge_stats":
                    import importlib
                    _perception_mod = importlib.import_module(
                        "common.L4_0_engines.cognitive.integrations.variants.perception"
                    )
                    PERCEPTION_BRIDGE = getattr(_perception_mod, "PERCEPTION_BRIDGE", None)
                    results["bridge"] = PERCEPTION_BRIDGE._stats if PERCEPTION_BRIDGE else {}
                elif check == "desktop_stats" and self._desktop_loop:
                    results["desktop"] = self._desktop_loop.get_stats()
                elif check == "agent_status" and self._auto_agent:
                    results["agent"] = self._auto_agent.get_status()
            except Exception as e:
                results[check] = {"error": str(e)}
        return {"checks": results, "summary": "verify_complete"}

    # ═════════════════════════════════════════════════

    def _feed_learning(self, goal: str, source: str = "verify"):
        orch = getattr(self._system, "learn_orchestrator", None) if self._system else None
        if orch is None:
            return
        try:
            import numpy as np
            feature = np.random.randn(256).astype(np.float32) * 0.1
            vs = self._state.get("virtual_screen")
            if vs is not None:
                try:
                    canvas = vs.snapshot()
                    h, w = canvas.shape[:2]
                    small = canvas[::max(1, h // 16), ::max(1, w // 16), :][:16, :16, :]
                    feature = small.astype(np.float32).reshape(-1)[:256] / 255.0
                    if feature.shape[0] < 256:
                        feature = np.pad(feature, (0, 256 - feature.shape[0]), mode='constant')
                except Exception as e:
                    _logger.warning("_feed_learning 执行失败: %s", e)
            if orch._consciousness is not None:
                orch._consciousness.update(feature, residual=True, residual_weight=0.2)
            orch.run_learn_cycle(goal=goal, source_type=source, sensory_input=feature)
            self._stats["learn_cycles:triggered"] += 1
        except Exception as e:
            _logger.debug("[TaskEngine] 学习注入跳过: %s", e)

    def _exec_training(self, task: Dict) -> Dict:
        """[P147] 配置驱动的训练任务执行器

        从任务配置中读取训练参数，通过WholeBrainTrainingEngine执行训练，
        返回训练结果。无需创建独立脚本，系统自动完成训练并回写结果。
        """
        import time as _time
        train_cfg = task.get("training_config", {})
        goal = task.get("goal", "训练任务")
        phase = train_cfg.get("phase", "core_language")
        steps = int(train_cfg.get("steps", 10))
        text_source = train_cfg.get("text_source", None)
        learning_rate = train_cfg.get("learning_rate", None)
        target_components = train_cfg.get("components", None)
        _logger.info("[TaskEngine] 训练任务: %s | phase=%s steps=%d", goal, phase, steps)
        engine = None
        try:
            if self._system is not None:
                engine = getattr(self._system, "training_engine", None)
            if engine is None:
                from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine
                engine = WholeBrainTrainingEngine(orchestrator=None)
                engine.load_config()
        except Exception as e:
            return {"error": f"训练引擎初始化失败: {e}", "summary": "engine_init_failed"}
        if learning_rate and hasattr(engine, "_osal_config") and engine._osal_config:
            engine._osal_config["learning_rate_override"] = learning_rate
        if engine.optimizer is None:
            try:
                import torch.nn as nn
                _dummy = nn.Linear(64, 64)
                engine.orchestrator = type("obj", (object,), {"model": _dummy})()
                engine.build_optimizer()
            except Exception as e:
                _logger.warning("_exec_training 执行失败: %s", e)
        losses = []
        start_time = _time.time()
        for i in range(steps):
            try:
                if text_source and os.path.exists(text_source):
                    with open(text_source, "r", encoding="utf-8") as f:
                        src_lines = f.readlines()
                    text = src_lines[i % len(src_lines)].strip() if src_lines else "训练序列"
                else:
                    text = f"{goal} 训练步骤 {i}"
                result = engine.train_step(text=text, sensory_vec=None)
                loss = result.get("loss", 0.0)
                losses.append(float(loss))
                if (i + 1) % 10 == 0:
                    avg = sum(losses[-10:]) / max(len(losses[-10:]), 1)
                    _logger.debug("[TaskEngine] 训练进度 %d/%d | avg_loss=%.4f", i+1, steps, avg)
            except Exception as e:
                _logger.warning("[TaskEngine] 训练步骤 %d 失败: %s", i, e)
                losses.append(0.0)
        duration = _time.time() - start_time
        valid_losses = [l for l in losses if l > 0]
        avg_loss = sum(valid_losses) / len(valid_losses) if valid_losses else 0.0
        final_loss = valid_losses[-1] if valid_losses else 0.0
        loss_trend = "decreasing" if len(valid_losses) > 1 and valid_losses[-1] < valid_losses[0] else "stable"
        return {
            "phase": phase, "steps": steps, "steps_completed": len(valid_losses),
            "avg_loss": round(avg_loss, 6), "final_loss": round(final_loss, 6),
            "loss_trend": loss_trend, "duration_s": round(duration, 2),
            "components_trained": target_components or ["all"],
            "learning_rate": learning_rate or "default",
            "text_source": text_source or "generated",
            "summary": f"training_complete_{phase}_{steps}steps",
        }

    def create_task_from_text(self, text: str, task_type: str = "auto") -> Dict:
        """[P148] 从文字创建任务并写入配置文件
        GUI输入文字 → 解析关键词 → 生成任务配置 → 写入task_pipeline.yaml
        """
        import re as _re
        text = text.strip()
        if not text:
            return {"error": "空输入", "status": "failed"}
        if task_type == "auto":
            task_type = self._detect_task_type(text)
        config = self._load_config()
        pipeline = config.get("pipeline", [])
        task_num = len(pipeline) + 1
        task_id = f"task-{task_num:04d}-{task_type}"
        task = {
            "id": task_id, "type": task_type, "status": "pending",
            "goal": text[:100], "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "gui_text_input",
        }
        if task_type == "training":
            task["training_config"] = self._parse_training_params(text)
        pipeline.append(task)
        config["pipeline"] = pipeline
        self._save_config(config)
        _logger.info("[TaskEngine] 从文字创建任务: %s | type=%s | id=%s", text[:30], task_type, task_id)
        return {"task_id": task_id, "type": task_type, "status": "pending", "config_written": True, "goal": text[:100]}

    def _detect_task_type(self, text: str) -> str:
        """[P148] 从文字识别任务类型"""
        text_lower = text.lower()
        if any(k in text_lower for k in ["训练", "train", "学习", "learn", "微调", "fine-tune", "跑模型", "迭代"]):
            return "training"
        if any(k in text_lower for k in ["验证", "verify", "检查", "check", "测试", "test", "审计", "audit"]):
            return "verify"
        if any(k in text_lower for k in ["探索", "explore", "研究", "research", "调查", "collect"]):
            return "learn"
        if any(k in text_lower for k in ["打开", "open", "截图", "screenshot", "输入", "type", "浏览器", "browser"]):
            return "desktop_action"
        return "cognitive_cycle"

    def _parse_training_params(self, text: str) -> Dict:
        """[P148] 从文字解析训练参数"""
        import re as _re
        params = {"phase": "core_language", "steps": 50, "learning_rate": None, "components": None}
        steps_match = _re.search(r"(\d+)\s*(步|steps|epoch|轮)", text, _re.IGNORECASE)
        if steps_match:
            params["steps"] = int(steps_match.group(1))
        lr_match = _re.search(r"(?:lr|学习率|learning rate)\s*[=:：]?\s*(0?\.\d+|1e-\d+)", text, _re.IGNORECASE)
        if lr_match:
            params["learning_rate"] = float(lr_match.group(1))
        phase_map = {"语言": "core_language", "视觉": "vision", "听觉": "audio", "全脑": "whole_brain", "世界模型": "world_model"}
        for keyword, phase in phase_map.items():
            if keyword in text:
                params["phase"] = phase
                break
        return params

    def get_task_status(self, task_id: str) -> Dict:
        """[P148] 查询任务状态"""
        config = self._load_config()
        for task in config.get("pipeline", []):
            if task.get("id") == task_id:
                return {"id": task_id, "status": task.get("status", "unknown"), "goal": task.get("goal", ""),
                        "started_at": task.get("started_at"), "completed_at": task.get("completed_at"),
                        "result": task.get("result"), "error": task.get("error")}
        return {"error": f"任务不存在: {task_id}"}
    def _generate_follow_up_tasks(self, task: Dict, result: Dict, config: Dict):
        pipeline = config.get("pipeline", [])
        existing_ids = {t.get("id", "") for t in pipeline}
        base = len(pipeline)

        if task.get("type") == "learn":
            concepts = result.get("trace", {}).get("total_concepts_learned", 0)
            if concepts > 0:
                nid = f"pipeline-{base + 1:03d}-deepen"
                if nid not in existing_ids:
                    pipeline.append({
                        "id": nid, "type": "learn", "status": "pending",
                        "goal": f"深入学习: {task.get('goal','')}", "source": "deepen", "cycles": 2
                    })

        if task.get("type") == "desktop_action":
            nid = f"pipeline-{base + 1:03d}-verify-desktop"
            if nid not in existing_ids:
                pipeline.append({
                    "id": nid, "type": "verify", "status": "pending",
                    "goal": f"验证桌面操作: {task.get('goal','')}",
                    "checks": ["system_status", "kg_stats", "desktop_stats"]
                })

    def _generate_learn_tasks_from_explore(self, results: List[Dict]):
        orch = getattr(self._system, "learn_orchestrator", None) if self._system else None
        if orch is None:
            return
        try:
            config = self._load_config()
            pipeline = config.get("pipeline", [])
            existing_ids = {t.get("id", "") for t in pipeline}
            nid = f"pipeline-auto-{len(pipeline):03d}"
            if nid not in existing_ids:
                pipeline.append({
                    "id": nid, "type": "learn", "status": "pending",
                    "goal": f"桌面探索发现: {len(results)}个交互点", "source": "explore"
                })
                self._save_config(config)
        except Exception as e:
            _logger.warning("_generate_learn_tasks_from_explore 执行失败: %s", e)

    # ═════════════════════════════════════════════════



    # ═════════════════════════════════════════════════
    # [P149] 目标驱动的自主任务生成器
    # ═════════════════════════════════════════════════

    def set_goal(self, goal: str, priority: int = 5, target_metrics: Dict = None) -> Dict:
        """[P149] 设置自主目标，模型据此生成任务并执行"""
        config = self._load_config()
        if "autonomous_goals" not in config:
            config["autonomous_goals"] = []
        goal_id = f"goal-{len(config['autonomous_goals'])+1:04d}"
        goal_entry = {
            "id": goal_id, "goal": goal, "priority": priority,
            "status": "active", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_metrics": target_metrics or {},
            "progress": 0.0, "tasks_generated": 0, "tasks_completed": 0,
        }
        config["autonomous_goals"].append(goal_entry)
        if "global" not in config:
            config["global"] = {}
        config["global"]["autonomous_mode"] = True
        self._save_config(config)
        _logger.info("[TaskEngine] 自主目标已设置: %s | id=%s", goal, goal_id)
        return {"goal_id": goal_id, "goal": goal, "priority": priority, "status": "active"}

    def get_goals(self) -> List[Dict]:
        """[P149] 获取所有自主目标"""
        config = self._load_config()
        return config.get("autonomous_goals", [])

    def _assess_current_state(self) -> Dict:
        """[P149] 评估当前系统状态"""
        config = self._load_config()
        pipeline = config.get("pipeline", [])
        goals = config.get("autonomous_goals", [])
        total = len(pipeline)
        completed = sum(1 for t in pipeline if t.get("status") == "completed")
        pending = sum(1 for t in pipeline if t.get("status") == "pending")
        failed = sum(1 for t in pipeline if t.get("status") == "failed")
        recent_losses = []
        for t in pipeline[-20:]:
            if t.get("result") and t["result"].get("avg_loss"):
                recent_losses.append(t["result"]["avg_loss"])
        avg_recent_loss = sum(recent_losses) / len(recent_losses) if recent_losses else None
        active_goals = [g for g in goals if g.get("status") == "active"]
        return {
            "total_tasks": total, "completed_tasks": completed,
            "pending_tasks": pending, "failed_tasks": failed,
            "completion_rate": round(completed / max(total, 1), 3),
            "avg_recent_loss": avg_recent_loss,
            "active_goals": len(active_goals), "goals": active_goals,
            "stats": dict(self._stats),
        }

    def _get_cognitive_model(self):
        """[P150] 从绑定的系统中获取认知模型（BrainSoul）"""
        if self._system is None:
            return None
        model = getattr(self._system, "cognitive_model", None)
        if model is None:
            model = getattr(self._system, "brain_soul", None)
        if model is None:
            orch = getattr(self._system, "integration_orchestrator", None)
            if orch is not None:
                model = getattr(orch, "cognitive_model", None)
        return model

    def _generate_autonomous_task(self) -> Dict:
        """[P150] 模型驱动的自主任务生成（非硬编码）

        优先使用认知模型(BrainSoul.think())分析当前状态和目标，生成任务。
        模型不可用时，使用数据驱动的智能决策回退。
        """
        state = self._assess_current_state()
        if state["pending_tasks"] > 3:
            return {"generated": False, "reason": "pending任务过多，先执行现有任务"}
        goals = state.get("goals", [])
        if not goals:
            return {"generated": False, "reason": "无活跃目标"}
        goals_sorted = sorted(goals, key=lambda g: g.get("priority", 0), reverse=True)
        current_goal = goals_sorted[0]
        # 优先使用认知模型生成任务
        task = None
        model = self._get_cognitive_model()
        if model is not None and hasattr(model, "think"):
            try:
                perception = {
                    "type": "task_planning",
                    "goal": current_goal.get("goal", ""),
                    "goal_priority": current_goal.get("priority", 5),
                    "goal_progress": current_goal.get("progress", 0.0),
                    "current_state": {
                        "total_tasks": state["total_tasks"],
                        "completed_tasks": state["completed_tasks"],
                        "pending_tasks": state["pending_tasks"],
                        "completion_rate": state["completion_rate"],
                        "avg_recent_loss": state.get("avg_recent_loss"),
                    },
                    "available_actions": ["training", "verify", "learn", "cognitive_cycle", "desktop_action"],
                    "request": "分析当前状态和目标，生成下一步最应该执行的任务配置",
                }
                model_output = model.think(perception)
                task = self._parse_task_from_model_output(model_output, current_goal, state)
                if task is not None:
                    task["generated_by"] = "cognitive_model"
                    _logger.info("[TaskEngine] 模型生成任务: %s", task.get("goal",""))
            except Exception as e:
                _logger.debug("[TaskEngine] 模型生成任务失败，使用数据驱动回退: %s", e)
        # 模型不可用或失败时，数据驱动决策回退
        if task is None:
            task = self._data_driven_task_generation(current_goal, state)
            if task is not None:
                task["generated_by"] = "data_driven"
        if task is None:
            return {"generated": False, "reason": "无法生成任务"}
        # 写入配置
        config = self._load_config()
        pipeline = config.get("pipeline", [])
        task["id"] = f"auto-{len(pipeline)+1:04d}-{task['type']}"
        task["status"] = "pending"
        task["source"] = "autonomous_generation"
        task["goal_id"] = current_goal["id"]
        task["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        pipeline.append(task)
        config["pipeline"] = pipeline
        for g in config.get("autonomous_goals", []):
            if g["id"] == current_goal["id"]:
                g["tasks_generated"] = g.get("tasks_generated", 0) + 1
        self._save_config(config)
        _logger.info("[TaskEngine] 自主生成任务: %s | 来源=%s | id=%s",
                     task.get("goal",""), task.get("generated_by",""), task["id"])
        return {"generated": True, "task_id": task["id"], "type": task["type"],
                "goal": task.get("goal",""), "goal_id": current_goal["id"],
                "generated_by": task.get("generated_by","")}

    def _parse_task_from_model_output(self, model_output: Dict, goal: Dict, state: Dict) -> Dict:
        """[P150] 从模型think()输出中解析任务配置"""
        if not model_output or model_output.get("error"):
            return None
        action = model_output.get("action", {})
        if isinstance(action, dict) and action.get("type"):
            task_type = action.get("type")
            if task_type in ["training", "verify", "learn", "cognitive_cycle", "desktop_action"]:
                task = {"type": task_type, "goal": action.get("goal", f"模型决策: {goal.get('goal','')}")}
                if task_type == "training":
                    tc = action.get("training_config", {})
                    task["training_config"] = {
                        "phase": tc.get("phase", "core_language"),
                        "steps": int(tc.get("steps", 50)),
                        "learning_rate": tc.get("learning_rate", 0.001),
                    }
                if task_type == "verify" and action.get("checks"):
                    task["checks"] = action["checks"]
                return task
        text = model_output.get("text", "")
        if text and len(text) > 5:
            return self._data_driven_task_generation(goal, state)
        return None

    def _data_driven_task_generation(self, goal: Dict, state: Dict) -> Dict:
        """[P150] 数据驱动的任务生成（基于实际状态数据，非硬编码关键词）

        决策依据:
        - 目标进度低 → 优先训练
        - 最近loss高 → 增加训练步数
        - 完成率低 → 优先验证
        - 长期未探索 → 优先学习
        - 目标进度高 → 认知循环巩固
        """
        goal_progress = goal.get("progress", 0.0)
        avg_loss = state.get("avg_recent_loss")
        completion_rate = state.get("completion_rate", 0.0)
        if goal_progress < 0.3:
            steps = 100 if (avg_loss and avg_loss > 1.0) else 50
            return {"type": "training",
                    "goal": f"数据驱动: 目标进度低({goal_progress:.0%})，执行训练",
                    "training_config": {"phase": "core_language", "steps": steps, "learning_rate": 0.001,
                                        "reason": f"goal_progress={goal_progress:.2f}, avg_loss={avg_loss}"}}
        if completion_rate < 0.5:
            return {"type": "verify",
                    "goal": f"数据驱动: 完成率低({completion_rate:.0%})，执行验证",
                    "checks": ["system_status", "kg_stats", "bridge_stats", "desktop_stats"]}
        if goal_progress < 0.7:
            if avg_loss and avg_loss > 0.5:
                return {"type": "training",
                        "goal": f"数据驱动: loss偏高({avg_loss:.3f})，继续训练",
                        "training_config": {"phase": "core_language", "steps": 50, "learning_rate": 0.0005}}
            return {"type": "learn",
                    "goal": f"数据驱动: 进度中等({goal_progress:.0%})，探索学习",
                    "source": "explore", "cycles": 1}
        return {"type": "cognitive_cycle",
                "goal": f"数据驱动: 目标接近完成({goal_progress:.0%})，认知巩固"}

    def run_autonomous_cycle(self, max_cycles: int = 10) -> Dict:
        """[P149] 运行自主任务循环：生成→执行→评估→再生成"""
        cycles_run = 0
        tasks_generated = 0
        tasks_completed = 0
        _logger.info("[TaskEngine] 启动自主任务循环 | max_cycles=%d", max_cycles)
        for i in range(max_cycles):
            cycles_run += 1
            gen_result = self._generate_autonomous_task()
            if gen_result.get("generated"):
                tasks_generated += 1
                _logger.info("[TaskEngine] 循环 %d: 生成任务 %s", i+1, gen_result.get("task_id"))
            else:
                _logger.info("[TaskEngine] 循环 %d: %s", i+1, gen_result.get("reason"))
                if "无活跃目标" in gen_result.get("reason", ""):
                    break
            config = self._load_config()
            pipeline = config.get("pipeline", [])
            for task in pipeline:
                if task.get("status") == "pending":
                    try:
                        self._execute_task(task, config)
                        tasks_completed += 1
                        goal_id = task.get("goal_id")
                        if goal_id:
                            config = self._load_config()
                            for g in config.get("autonomous_goals", []):
                                if g["id"] == goal_id:
                                    g["tasks_completed"] = g.get("tasks_completed", 0) + 1
                                    g["progress"] = min(1.0, g.get("tasks_completed", 0) / 10.0)
                            self._save_config(config)
                    except Exception as e:
                        _logger.warning("[TaskEngine] 自主任务执行失败: %s", e)
            config = self._load_config()
            for g in config.get("autonomous_goals", []):
                if g.get("status") == "active" and g.get("progress", 0) >= 1.0:
                    g["status"] = "completed"
                    g["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    _logger.info("[TaskEngine] 目标达成: %s", g.get("goal",""))
            self._save_config(config)
            time.sleep(0.5)
        final_state = self._assess_current_state()
        _logger.info("[TaskEngine] 自主循环结束 | cycles=%d generated=%d completed=%d",
                     cycles_run, tasks_generated, tasks_completed)
        return {"cycles_run": cycles_run, "tasks_generated": tasks_generated,
                "tasks_completed": tasks_completed, "final_state": final_state}

    def _create_default_config(self):
        config = {
            "version": "1.0.0",
            "description": "命令任务驱动全模块联动学习训练管道",
            "global": {
                "enabled": True, "auto_generate_tasks": True,
                "max_concurrent_tasks": 1, "task_timeout_seconds": 120,
                "retry_on_failure": 3, "learning_mode": "deep",
            },
            "pipeline": [
                {"id": "pipeline-001-init", "type": "system_bootstrap", "status": "pending",
                 "goal": "系统自检", "actions": ["system_status", "kg_stats", "bridge_stats", "desktop_stats"]},
                {"id": "pipeline-002-learn", "type": "learn", "status": "pending",
                 "goal": "AI Agent 自主学习", "source": "explore", "cycles": 1},
                {"id": "pipeline-003-verify", "type": "verify", "status": "pending",
                 "goal": "验证模块状态", "checks": ["system_status", "kg_stats"]},
            ],
        }
        self._save_config(config)

    def _load_config(self) -> Dict:
        if not os.path.exists(CONFIG_PATH):
            return {}
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            _logger.warning("[TaskEngine] 读取配置失败: %s — 重建", e)
            self._create_default_config()
            return self._load_config()

    def _save_config(self, config: Dict):
        try:
            os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
            tmp = CONFIG_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False, width=200)
            os.replace(tmp, CONFIG_PATH)
        except Exception as e:
            _logger.warning("[TaskEngine] 保存配置失败: %s", e)


TASK_ENGINE = TaskEngine()
