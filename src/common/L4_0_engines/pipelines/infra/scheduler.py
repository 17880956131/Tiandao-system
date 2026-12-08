from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from common.L1_0_definitions.constants.path_constants import DATA_DIR
from common.L4_0_engines.pipelines.infra._types import (
    PipelineStepResult,
    PipelineCycleReport,
    ContextInjector
)

_logger = logging.getLogger("PipelineScheduler")

RESIDUAL_MAP: Dict[str, List[Tuple[str, str, List[str]]]] = {
    "triple_verification_to_cognition": [
        ("残差1:虚拟屏原始帧→三线验证", "residual_screen_state",
         ["screen_state", "visual_features"]),
    ],
    "snn_learning_loop": [
        ("残差1:虚拟屏原始帧→SNN", "residual_screen_state",
         ["screen_state", "visual_features"]),
    ],
    "knowledge_graph_loop": [
        ("残差2:SNN权重更新→知识图谱", "residual_weight_update",
         ["weight_update", "spikes"]),
    ],
    "user_learning_loop": [
        ("残差3:图谱更新→持续学习", "residual_graph_update",
         ["graph_update", "cognitive_sync"]),
    ],
}

class _ScreenCaptureBridge:
    def capture(self, ctx: dict = None):
        if ctx and isinstance(ctx, dict):
            frame = ctx.get("camera_frame")
            ss = ctx.get("screen_state")
            if isinstance(ss, dict):
                frame = ss.get("screenshot", frame)
            if frame is not None and hasattr(frame, "shape"):
                return {
                    "screenshot": frame,
                    "shape": frame.shape,
                    "source": "pipeline_bridge",
                }
        return {"screenshot": None, "shape": (0, 0), "source": "stub"}


class _KGAdapter:
    def __init__(self):
        self._kg = None

    def _get_kg(self):
        if self._kg is not None:
            return self._kg
        try:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            self._kg = KnowledgeGraph(name="pipeline_kg")
            return self._kg
        except Exception as e:
            _logger.warning("_get_kg 执行失败: %s", e)
            return None

    def save_snapshot(self, graph_update: dict = None):
        kg = self._get_kg()
        if kg is None:
            return {"saved": False, "reason": "kg_not_available"}
        try:
            import json
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            data = {
                "nodes": list(kg.get_all_nodes()),
                "edge_count": len(kg.get_all_edges()),
            }
            if graph_update and isinstance(graph_update, dict):
                data["update_source"] = graph_update.get("source", "pipeline")
            with open(DATA_DIR / "knowledge_graph.json", "w") as f:
                json.dump(data, f, ensure_ascii=False, default=str)
            return {"saved": True, "nodes": data["nodes"][:5], "edges": data["edge_count"]}
        except Exception as e:
            return {"saved": False, "error": str(e)[:80]}

    def inject_knowledge(self, graph_update: dict = None):
        kg = self._get_kg()
        if kg is None:
            return {"injected": False}
        if graph_update and isinstance(graph_update, dict):
            source = graph_update.get("source", "pipeline")
            if "nodes" in graph_update:
                for n in graph_update["nodes"]:
                    kg.add_node(n, {"source": source, "from": "graph_update"})
        return {"injected": True, "node_count": len(kg.get_all_nodes())}


class _CognitiveBridge:
    def __init__(self):
        self._model = None
        self._frame_counter = 0
        self._use_preprocessor = True
        self._batch_enabled = True

    def set_model(self, model):
        self._model = model

    def extract_features(self, ctx: dict = None):
        frame = None
        if ctx and isinstance(ctx, dict):
            frame = ctx.get("camera_frame")
            ss = ctx.get("screen_state")
            if isinstance(ss, dict):
                frame = ss.get("screenshot", frame)

        if frame is not None and hasattr(frame, "shape"):
            try:
                from common.L4_0_engines.pipelines.infra.preprocessor import (
                    get_preprocessor, get_gpu_engine,
                )
                pp = get_preprocessor()
                pre = pp.preprocess(frame)

                gpu = get_gpu_engine()
                if gpu.is_ready():
                    gpu.queue_frame(pre["sensory_vector"])
                    batch_result = gpu.infer_batch()
                    if batch_result:
                        latents = batch_result["latents"]
                        feat = latents[-1].flatten()[:128] if len(latents.shape) > 1 else latents.flatten()[:128]
                    else:
                        single = gpu.infer_single(pre["sensory_vector"])
                        feat = single["latents"].flatten()[:128]
                    return {"features": feat[:128], "source": "gpu_inference",
                            "device": gpu.device, "frame": pp.frame_counter}
                elif self._model is not None:
                    import torch
                    t = torch.tensor(pre["sensory_vector"], dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        latent = self._model.encode_sensory(t)
                    feat = latent.numpy().flatten()[:128]
                    return {"features": feat[:128], "source": "cpu_inference",
                            "frame": pp.frame_counter}
            except Exception as e:
                _logger.debug("extract_features 执行失败: %s", e)
                import traceback
                _logger.debug('跳过: %s', traceback.format_exc()[-120:])
        self._frame_counter += 1
        return {"features": np.zeros(128, dtype=np.float32), "source": "stub"}

    def detect_objects(self, ctx: dict = None):
        return {"objects": [], "count": 0, "source": "cognitive_bridge"}

    def update_knowledge_graph(self, scene_objects: dict = None):
        kg = _kg_adapter._get_kg()
        node_count = len(kg.get_all_nodes()) if kg else 0
        return {"graph_features": np.zeros(128, dtype=np.float32), "node_count": node_count}

    def process_frame(self, inputs: dict = None):
        vis = np.zeros(128, dtype=np.float32)
        gf = np.zeros(128, dtype=np.float32)
        if inputs and isinstance(inputs, dict):
            vf = inputs.get("visual_features")
            gff = inputs.get("graph_features")
            if isinstance(vf, dict):
                vis = np.asarray(vf.get("features", vis)).flatten()[:128]
            elif isinstance(vf, np.ndarray):
                vis = vf.flatten()[:128]
            if isinstance(gff, dict):
                gf = np.asarray(gff.get("graph_features", gf)).flatten()[:128]
            elif isinstance(gff, np.ndarray):
                gf = gff.flatten()[:128]
        cognitive = 0.6 * vis + 0.4 * gf
        norm = np.linalg.norm(cognitive) or 1e-12
        return {"state": cognitive / norm, "dim": 128, "source": "cognitive_bridge"}

    def learn_from_feedback(self, inputs: dict = None):
        return {"learning_update": 0.001, "source": "cognitive_bridge"}


class _WorldModelBridge:
    def get_current_state(self, ctx: dict = None):
        cog = np.zeros(128, dtype=np.float32)
        if ctx and isinstance(ctx, dict):
            cs = ctx.get("cognitive_state")
            if isinstance(cs, dict):
                cog = np.asarray(cs.get("state", cog)).flatten()[:128]
        return {"state": cog, "dim": 128}

    def simulate(self, current_state: dict = None):
        s = np.zeros(128, dtype=np.float32)
        if current_state and isinstance(current_state, dict):
            s = np.asarray(current_state.get("state", s)).flatten()[:128]
        noise = np.random.default_rng().normal(0, 0.01, 128)
        predicted = s + noise
        return {"state": predicted, "dim": 128, "source": "world_model_bridge"}

    def verify_prediction(self, inputs: dict = None):
        ps = np.zeros(128, dtype=np.float32)
        cs = np.zeros(128, dtype=np.float32)
        if inputs and isinstance(inputs, dict):
            pd = inputs.get("predicted_state")
            cd = inputs.get("current_state")
            if isinstance(pd, dict):
                ps = np.asarray(pd.get("state", ps)).flatten()[:128]
            if isinstance(cd, dict):
                cs = np.asarray(cd.get("state", cs)).flatten()[:128]
        cos = float(np.dot(ps, cs) / (np.linalg.norm(ps) * np.linalg.norm(cs) + 1e-12))
        return {"cosine_similarity": max(0.0, cos), "verified": cos > 0.5}

    def update(self, verification_result: dict = None):
        return {"cognitive_update": 0.001, "source": "world_model_bridge"}


class _TripleVerificationBridge:
    def receive_input(self, ctx: dict = None):
        return {"input_type": "multimodal", "source": "triple_bridge"}

    def verify(self, multimodal_input: dict = None):
        return {"verified": True, "confidence": 0.8, "source": "triple_bridge"}

    def run_loop(self, verified_input: dict = None):
        return {"state": np.zeros(128, dtype=np.float32), "verified": True}

    def process(self, verified_state: dict = None):
        return {"cognitive_update": 0.001, "source": "triple_bridge"}


class _DataCollectorBridge:
    def collect(self, ctx: dict = None):
        return {"batch_size": 0, "source": "data_collector_bridge"}

    def ingest(self, behavior_batch: dict = None):
        return {"data_count": 0, "source": "data_collector_bridge"}

    def notify_model_updated(self, learning_result: dict = None):
        return {"notified": True}


_kg_adapter = _KGAdapter()
_screen_bridge = _ScreenCaptureBridge()
_cognitive_bridge = _CognitiveBridge()
_world_model_bridge = _WorldModelBridge()
_triple_bridge = _TripleVerificationBridge()
_data_bridge = _DataCollectorBridge()


def _resolve_config_path(name: str, fallback: str) -> str:
    try:
        import os
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


class PipelineScheduler(BaseModule):
    def __init__(self, config_path: str = None,
                 meta_path: str = None):
        if config_path is None:
            config_path = _resolve_config_path(
                "layer5_engines", "configs/model/layers/layer5_engines.yaml")
        if meta_path is None:
            meta_path = _resolve_config_path(
                "_meta", "configs/layers/_meta.yaml")
        self._config_path = config_path
        self._meta_path = meta_path
        self._pipelines: Dict[str, Any] = {}
        self._pipeline_order: List[str] = []
        self._context: Dict[str, Any] = {}
        self._residual_stash: Dict[str, Any] = {}
        self._cycle = 0
        self._running = False
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()
        self._context_lock = threading.Lock()
        self._module_cache: Dict[str, Any] = {}
        self._context_injector: Optional[ContextInjector] = None

        # ── 频率配置（从 _meta.yaml 读取） ──
        self._default_frequency: float = 5.0
        self._pipeline_frequencies: Dict[str, float] = {}
        self._max_parallel: int = 4
        self._thread_pool_size: int = 8
        self._enable_async: bool = True
        self._executor: Optional[ThreadPoolExecutor] = None

        self._init_bridges()
        self._load_config()
        self._load_meta_schedule()  # 读取频率配置

    def _init_bridges(self):
        self._module_cache["screen_capture"] = _screen_bridge
        self._module_cache["cognitive_multimodal_loop"] = _cognitive_bridge
        self._module_cache["snn_lif"] = None
        self._module_cache["snn_action_generator"] = None
        self._module_cache["action_executor"] = None
        self._module_cache["multimodal_integration"] = _triple_bridge
        self._module_cache["triple_line_verification"] = _triple_bridge
        self._module_cache["bidirectional_verification"] = _triple_bridge
        self._module_cache["cognitive_matrix_unified"] = _triple_bridge
        self._module_cache["unified_world_model"] = _world_model_bridge
        self._module_cache["knowledge_graph"] = _kg_adapter
        self._module_cache["data_collector"] = _data_bridge
        self._module_cache["learning_scheduler"] = _data_bridge
        self._module_cache["model_update_pusher"] = _data_bridge

    def set_context_injector(self, injector: ContextInjector):
        self._context_injector = injector

    def inject_module(self, module_name: str, instance: Any):
        self._module_cache[module_name] = instance

    def _load_config(self):
        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        except Exception as e:
            _logger.debug("_load_config 执行失败: %s", e)
            _logger.warning("无法加载管道配置 %s", self._config_path)
            return

        raw = cfg.get("pipelines", {})
        self._pipeline_order = []
        self._pipelines = {}

        order_map = {
            "virtual_screen_to_action": 1,
            "triple_verification_to_cognition": 2,
            "world_model_simulation": 3,
            "snn_learning_loop": 4,
            "knowledge_graph_loop": 5,
            "user_learning_loop": 6,
        }

        for key in sorted(raw.keys(), key=lambda k: order_map.get(k, 99)):
            pl = raw[key]
            if not pl.get("enabled", True):
                continue
            self._pipelines[key] = pl
            self._pipeline_order.append(key)

        _logger.info("[Pipeline] 加载 %d 条管道: %s",
                      len(self._pipeline_order),
                      " → ".join(self._pipeline_order))

    def _load_meta_schedule(self):
        """从 _meta.yaml 读取每条管道的声明频率和并发配置"""
        try:
            with open(self._meta_path, "r", encoding="utf-8") as f:
                meta = yaml.safe_load(f) or {}
        except Exception as e:
            _logger.warning("_load_meta_schedule 执行失败: %s", e)
            _logger.info("[Pipeline] _meta.yaml 不可用，使用默认 5.0 Hz")
            return

        schedule = meta.get("schedule", {})
        self._default_frequency = float(schedule.get("default_frequency", 5.0))
        self._pipeline_frequencies = {}

        freq_map = schedule.get("pipeline_frequencies", {})
        for name, freq_val in freq_map.items():
            if freq_val == "on_trigger":
                continue  # 事件触发型管道不在定时循环中执行
            self._pipeline_frequencies[name] = float(freq_val)

        concurrency = schedule.get("concurrency", {})
        self._max_parallel = int(concurrency.get("max_parallel_pipelines", 4))
        self._thread_pool_size = int(concurrency.get("thread_pool_size", 8))
        self._enable_async = bool(concurrency.get("enable_async", True))

        _logger.info(
            "[Pipeline] 频率配置: %s | max_parallel=%d pool=%d",
            {k: f"{v:.0f}Hz" for k, v in self._pipeline_frequencies.items()
             if k in self._pipeline_order},
            self._max_parallel, self._thread_pool_size,
        )

    def _resolve_module(self, module_name: str) -> Optional[Any]:
        if module_name in self._module_cache:
            return self._module_cache[module_name]
        return self._make_stub(module_name)

    def _make_stub(self, module_name: str) -> Any:
        class _Stub:
            def __getattr__(self, name):
                def _stub_method(*a, **kw):
                    return {"stub": True, "module": module_name, "action": name}
                return _stub_method
        return _Stub()

    def _call_step(self, module_name: str, action: str,
                   input_val: Any, step_meta: dict = None) -> Tuple[Any, float]:
        t0 = time.perf_counter()
        obj = self._resolve_module(module_name)
        step_meta = step_meta or {}

        try:
            method = getattr(obj, action, None)
            if method is None:
                elapsed = (time.perf_counter() - t0) * 1000
                return {"stub": True, "reason": f"no method {action}"}, elapsed

            if input_val is not None:
                try:
                    result = method(input_val)
                except TypeError as e:
                    _logger.warning("_call_step 执行失败: %s", e)
                    result = method()
            else:
                try:
                    with self._lock:
                        ctx_copy = dict(self._context)
                    result = method(ctx_copy)
                except TypeError as e:
                    _logger.warning("_call_step 执行失败: %s", e)
                    result = method()

            elapsed = (time.perf_counter() - t0) * 1000
            return result, elapsed
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            _logger.warning("[PipelineScheduler] 步骤 %s.%s 异常: %s",
                           step_meta.get("module", module_name),
                           step_meta.get("action", action),
                           str(e)[:150])
            return {"error": str(e)[:120]}, elapsed

    def _apply_residuals(self, pipeline_key: str):
        residuals = RESIDUAL_MAP.get(pipeline_key, [])
        applied = []
        for label, stash_key, source_keys in residuals:
            missing = [k for k in source_keys if k not in self._context]
            if missing:
                continue
            residual_data = {k: self._context.get(k) for k in source_keys}
            self._residual_stash[stash_key] = residual_data
            self._context[stash_key] = residual_data
            applied.append(label)
        return applied

    def run_pipeline(self, pipeline_key: str) -> List[PipelineStepResult]:
        cfg = self._pipelines.get(pipeline_key)
        if not cfg:
            return []

        with self._lock:
            applied = self._apply_residuals(pipeline_key)
        steps_cfg = cfg.get("steps", [])
        results: List[PipelineStepResult] = []

        for s in steps_cfg:
            input_key = s.get("input")
            input_val = None

            with self._lock:
                if isinstance(input_key, str) and input_key:
                    input_val = self._context.get(input_key, None)
                elif isinstance(input_key, list):
                    input_val = {k: self._context.get(k) for k in input_key}
                elif input_key is None:
                    input_val = dict(self._context)

            output_val, elapsed = self._call_step(
                s.get("module", ""), s.get("action", ""), input_val,
            )
            output_key = s.get("output")
            if output_key and output_val is not None:
                with self._lock:
                    self._context[output_key] = output_val

            results.append(PipelineStepResult(
                step_index=s["step"],
                step_name=s["name"],
                module_name=s.get("module", ""),
                action=s.get("action", ""),
                output_value=output_val,
                elapsed_ms=round(elapsed, 3),
            ))

        return results

    def run_one_cycle(self) -> PipelineCycleReport:
        self._cycle += 1
        t0 = time.perf_counter()
        report = PipelineCycleReport(cycle=self._cycle)

        self._context.clear()

        if self._context_injector is not None:
            try:
                injected = self._context_injector(self._cycle, {})
                if isinstance(injected, dict):
                    self._context.update(injected)
            except Exception as exc:
                _logger.debug("[Pipeline] 上下文注入异常: %s", exc)

        for key in self._pipeline_order:
            step_results = self.run_pipeline(key)
            report.pipeline_results[key] = step_results

        report.total_elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

        ok_count = sum(
            1 for steps in report.pipeline_results.values()
            for s in steps if s.error is None
        )
        total = sum(len(s) for s in report.pipeline_results.values())
        report.cycle_status = "ok" if ok_count == total else "partial"

        if total > 0:
            non_stub = sum(
                1 for steps in report.pipeline_results.values()
                for s in steps
                if isinstance(s.output_value, dict) and not s.output_value.get("stub")
            )
            _logger.info(
                "[Pipeline] 周期 %d: %d/%d步 非桩=%d 残差=%s %.0fms",
                self._cycle, ok_count, total, non_stub,
                [k for k in self._residual_stash.keys()],
                report.total_elapsed_ms,
            )

        return report

    def start(self, interval_s: Optional[float] = None):
        """启动管道调度器

        优先使用 _meta.yaml 中每条管道的声明频率。如果未配置则使用 interval_s。
        每条管道独立线程，按各自频率执行。max_parallel 控制并发数。
        """
        if self._running:
            return
        self._running = True

        self._executor = ThreadPoolExecutor(max_workers=self._thread_pool_size)

        for pipe_key in self._pipeline_order:
            hz = self._pipeline_frequencies.get(pipe_key, interval_s)
            if hz is None:
                hz = self._default_frequency
            if isinstance(hz, (int, float)):
                hz = float(hz)
            else:
                hz = self._default_frequency

            pipe_interval = 1.0 / max(hz, 0.01)

            t = threading.Thread(
                target=self._pipe_loop,
                args=(pipe_key, pipe_interval),
                daemon=True,
                name=f"pipe-{pipe_key[:20]}",
            )
            t.start()
            self._threads.append(t)

        _logger.info(
            "[Pipeline] 调度器已启动 %d 管道线程 (max_parallel=%d)",
            len(self._threads), self._max_parallel,
        )

    def stop(self):
        self._running = False
        if self._executor:
            self._executor.shutdown(wait=False)
        for t in self._threads:
            t.join(timeout=3)
        self._threads.clear()
        _logger.info("[Pipeline] 调度器已停止 cycles=%d", self._cycle)

    def _pipe_loop(self, pipe_key: str, interval_s: float):
        while self._running:
            try:
                with self._lock:
                    self._cycle += 1
                result = self.run_pipeline(pipe_key)
                self._log_pipe_result(pipe_key, result)
            except Exception as e:
                _logger.debug("[Pipeline:%s] 异常: %s", pipe_key, str(e)[:120])
            time.sleep(interval_s)

    def _log_pipe_result(self, pipe_key: str, results: list):
        if not results:
            return
        ok = sum(1 for r in results if getattr(r, 'error', None) is None)
        total = len(results)
        non_stub = sum(
            1 for r in results
            if isinstance(getattr(r, 'output_value', None), dict)
            and not getattr(r, 'output_value', {}).get("stub")
        )
        if non_stub > 0 or ok < total:
            _logger.info(
                "[Pipeline:%s] cycle=%d ok=%d/%d non_stub=%d",
                pipe_key, self._cycle, ok, total, non_stub,
            )

    def run_one_cycle(self) -> PipelineCycleReport:
        """一次性执行所有管道（兼容旧接口）"""
        self._cycle += 1
        t0 = time.perf_counter()
        report = PipelineCycleReport(cycle=self._cycle)

        with self._context_lock:
            self._context.clear()

        if self._context_injector is not None:
            try:
                injected = self._context_injector(self._cycle, {})
                if isinstance(injected, dict):
                    with self._context_lock:
                        self._context.update(injected)
            except Exception as exc:
                _logger.debug("[Pipeline] 上下文注入异常: %s", exc)

        for key in self._pipeline_order:
            step_results = self.run_pipeline(key)
            report.pipeline_results[key] = step_results

        report.total_elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

        ok_count = sum(
            1 for steps in report.pipeline_results.values()
            for s in steps if s.error is None
        )
        total = sum(len(s) for s in report.pipeline_results.values())
        report.cycle_status = "ok" if ok_count == total else "partial"

        if total > 0:
            non_stub = sum(
                1 for steps in report.pipeline_results.values()
                for s in steps
                if isinstance(s.output_value, dict) and not s.output_value.get("stub")
            )
            _logger.info(
                "[Pipeline] 周期 %d: %d/%d步 非桩=%d 残差=%s %.0fms",
                self._cycle, ok_count, total, non_stub,
                [k for k in self._residual_stash.keys()],
                report.total_elapsed_ms,
            )

        return report

    def trigger(self, pipeline_key: str) -> List[PipelineStepResult]:
        """事件触发管道（用于 on_trigger 类型）"""
        return self.run_pipeline(pipeline_key)

    @property
    def context(self) -> Dict[str, Any]:
        return dict(self._context)

    @property
    def cycle_count(self) -> int:
        return self._cycle


_scheduler: Optional[PipelineScheduler] = None


def get_pipeline_scheduler(config_path: Optional[str] = None) -> PipelineScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = PipelineScheduler(
            config_path=config_path or "configs/model/layers/layer5_engines.yaml"
        )
    return _scheduler
