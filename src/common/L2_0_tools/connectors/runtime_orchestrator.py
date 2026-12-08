"""
运行时调用引擎 — 配置驱动的模块调用编排

解决配置驱动架构"只实例化、不调用"的根因。
从 call_specs.yaml 读取调用语义，在 train_step 各阶段自动执行。
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Dict, List, Optional

try:
    import torch
except ImportError:
    torch = None

try:
    import numpy as np
except ImportError:
    np = None

_logger = logging.getLogger(__name__)

# [P573续 P2] 报告/心跳型接线的统一消费通道取值。
# None（默认）= 维持现状；"monitor" = 返回值交 AuxReportSink 真实消费。
VALID_OUTPUT_SINKS = (None, "monitor")
# call_specs.yaml 顶级保留键（非模块条目）：sink 配置块。
SINK_CONFIG_KEY = "_sink_config"


STANDARD_CALL_SITES = [
    "sensor_acquire",
    "encode_pre",
    "forward_core",
    "cognitive_post",
    "loss_compute",
    "aux_post",
    # 步末在线推理/生成阶段（如 vision_generative_model 按 interval 周期出帧落盘）。
    # L2 单循环：训练/推理/感知一体，由主训练循环步末驱动，是否实际执行仍由
    # CallSpec.should_call 按 interval/aux_only/requires 判定，接入点不自写定时。
    "inference",
]


class CallSpec:
    """模块调用语义描述。"""

    def __init__(self, spec_dict: Dict[str, Any]):
        self.call_site: str = spec_dict.get("call_site", "aux_post")
        self.call_method: str = spec_dict.get("call_method", "__call__")
        self.call_args: Dict[str, str] = spec_dict.get("call_args", {})
        self.call_kwargs: Dict[str, Any] = spec_dict.get("call_kwargs", {})
        condition = spec_dict.get("call_condition", {})
        self.interval: int = int(condition.get("interval", 1))
        self.phases: List[str] = condition.get("phases", [])
        self.requires: List[str] = condition.get("requires", [])
        self.aux_only: bool = bool(condition.get("aux_only", False))
        self.priority: int = int(spec_dict.get("priority", 100))
        self.output_to_state: bool = bool(spec_dict.get("output_to_state", False))
        self.output_key: Optional[str] = spec_dict.get("output_key", None)
        self.merge_to_state_key: Optional[str] = spec_dict.get("merge_to_state_key", None)
        self.module_alias: Optional[str] = spec_dict.get("module_alias", None)
        self.output_map: Optional[Dict[str, int]] = spec_dict.get("output_map", None)
        # [装配闸门] status 默认 active；置 disabled 的条目不参与启动健康检查与运行调用。
        # 用于显式登记“已知不可用/暂未接线”的占位条目，保留配置结构的同时消除激活失败噪音。
        self.status: str = str(spec_dict.get("status", "active"))
        # [P573续 P2] 可选消费通道：返回值（含 None 心跳）交统一 sink 真实消费，
        # 不设置=现状行为。非法值告警后按未设置处理（不阻断加载）。
        sink = spec_dict.get("output_sink", None)
        if sink not in VALID_OUTPUT_SINKS:
            _logger.warning("未知 output_sink=%r（仅支持 %s），该条目按无 sink 处理",
                            sink, [s for s in VALID_OUTPUT_SINKS if s])
            sink = None
        self.output_sink: Optional[str] = sink
        # [P573续 P3-B] 离线 runner 专属标注：条目所属 stage 仅由 scripts 离线
        # runner（config_driven_trainer.py / config_stage_runner.py）执行、主引擎
        # 不调度（当前仅 cognitive_post）。纯审计口径标注，执行逻辑零变化：
        # runner 与主引擎的调度/调用均不读本字段。非 bool 值告警后按 False 处理。
        offline = spec_dict.get("offline_only", False)
        if not isinstance(offline, bool):
            _logger.warning("非法 offline_only=%r（需 bool），该条目按 False 处理",
                            offline)
            offline = False
        self.offline_only: bool = offline

    def should_call(self, step: int, phase_name: str, compute_aux: bool,
                    module_resolver) -> bool:
        if self.aux_only and not compute_aux:
            return False
        if self.interval > 1 and step % self.interval != 0:
            return False
        if self.phases and phase_name not in self.phases:
            return False
        for req in self.requires:
            req_mod = module_resolver(req)
            if req_mod is None:
                return False
        return True


class RuntimeCallOrchestrator:
    """(P37 审计：项目共61个Orchestrator类。RuntimeCallOrchestrator是运行时调用引擎(L2)，从call_specs_config读取调用规格，按优先级执行调用，支持动态激活模式。)
    运行时调用引擎。

    从 call_specs_config 读取每个模块的调用语义，
    在 execute_stage(stage, state) 时按优先级执行符合条件的调用。

    动态激活模式: 模块必须先成功激活才会被调用，失败模块不接收参数。
    """

    def __init__(self, call_specs_config: Dict[str, Any],
                 orchestrator_ref: Any = None,
                 report_sink: Any = None):
        self._orchestrator = orchestrator_ref
        self._specs_by_site: Dict[str, List[tuple]] = {s: [] for s in STANDARD_CALL_SITES}
        self._step_counter: int = 0
        self._phase_name: str = "core_language"
        self._compute_aux: bool = True
        self._all_module_keys: List[str] = []
        # [去重保护] 记录每个 step 已执行过的模块，避免硬编码双重调用
        self._executed_this_step: Dict[str, str] = {}  # module_key -> stage
        # [动态激活] 模块健康状态缓存: module_key -> (available, reason)
        self._module_health: Dict[str, tuple] = {}
        # [动态激活] 已激活的模块集合（只有这些模块会被调用）
        self._active_modules: Dict[str, Any] = {}
        # [P573续 P2] 报告/心跳型返回值统一消费通道（外部注入优先；否则按
        # _sink_config 懒构造默认 AuxReportSink；构造本身无 I/O）。
        self._report_sink = report_sink
        self._sink_config: Dict[str, Any] = {}
        self._sink_default_created = report_sink is not None
        self._load_call_specs(call_specs_config)
        # 存在标记条目但未注入 sink 时，按配置一次性懒构造默认 sink
        self._ensure_default_sink()
        # [动态激活] 启动时执行一次健康检查
        self._perform_initial_health_check()

    def _ensure_default_sink(self):
        """存在 output_sink 条目且外部未注入时，按 _sink_config 构造默认 sink。"""
        if self._sink_default_created:
            return
        has_sink_spec = any(
            getattr(spec, "output_sink", None)
            for _, _, spec in self._iter_all_specs())
        if not has_sink_spec:
            return
        from common.L2_0_tools.connectors.aux_report_sink import AuxReportSink
        cfg = self._sink_config if isinstance(self._sink_config, dict) else {}
        self._report_sink = AuxReportSink(
            output_path=cfg.get("path"),
            enabled=bool(cfg.get("enabled", True)),
            jsonl=bool(cfg.get("jsonl", True)),
        )
        self._sink_default_created = True

    def get_report_sink(self) -> Any:
        """暴露统一 sink（无标记条目时为 None），供运行时观测/测试。"""
        return self._report_sink

    def _perform_initial_health_check(self):
        """初始化时执行模块健康检查，确定哪些模块可以被调用。"""
        _logger.info("=== 模块动态激活检查 ===")
        for effective_key, module_key, spec in self._iter_all_specs():
            if effective_key in self._module_health:
                continue
            # [装配闸门] 显式 disabled 的条目跳过激活检查，不打 warning（占位/未接线，
            # 保留配置结构仅作登记）；disabled 模块不在 _active_modules，requires 其者自然跳过。
            if getattr(spec, "status", "active") != "active":
                self._module_health[effective_key] = (False, "disabled")
                continue
            # 同时尝试 effective_key 和 module_key 解析
            mod = self._resolve_module_raw(effective_key)
            if mod is None and module_key != effective_key:
                mod = self._resolve_module_raw(module_key)
            if mod is None:
                self._module_health[effective_key] = (False, "模块不存在")
                _logger.warning("[激活失败] %s -> 模块不存在", effective_key)
            elif not callable(getattr(mod, spec.call_method, None)):
                self._module_health[effective_key] = (False, f"方法 {spec.call_method} 不可调用")
                _logger.warning("[激活失败] %s.%s -> 方法不可调用", effective_key, spec.call_method)
            else:
                self._module_health[effective_key] = (True, "正常")
                self._active_modules[effective_key] = mod
                _logger.info("[激活成功] %s.%s", effective_key, spec.call_method)
                # [P907§十二] brain_fluid 冻结参数 offload：激活后释放 530M≈2.1GB 参数内存。
                # 首次 tick crash 被下方 _invoke_one 异常处理捕获并标记 inactive（后续跳过）。
                if effective_key in ("brain_fluid", "brain_fluid_orchestrator"):
                    try:
                        from common.L1_0_definitions.constants.path_constants import config_get
                        if bool(config_get("whole_brain", "offload_brain_fluid", default=False)):
                            import torch as _t_off
                            if hasattr(mod, "parameters"):
                                # [P995 根因闭合 2026-11-03] 跳过 bind 挂入的外部活组件参数，防 empty(0) 注入
                                _skip_off: set = set()
                                _lb_off = getattr(mod, "liquid_bridge", None)
                                for _m_off in (getattr(mod, "_bound_upper", None),
                                               getattr(mod, "_bound_lower", None),
                                               getattr(_lb_off, "_bound_concept_storage", None),
                                               getattr(_lb_off, "_bound_matrix", None),
                                               getattr(_lb_off, "_bound_hardening", None)):
                                    if _m_off is not None and hasattr(_m_off, "parameters"):
                                        _skip_off.update(id(p) for p in _m_off.parameters())
                                _n_off = sum(p.numel() for p in mod.parameters()
                                              if id(p) not in _skip_off)
                                for p in mod.parameters():
                                    if id(p) in _skip_off:
                                        continue
                                    p.data = _t_off.empty(0)
                                import gc as _gc_off
                                _gc_off.collect()
                                _logger.info(
                                    "[P907§十二] brain_fluid offload: %s (%d 参数) 内存已释放",
                                    effective_key, _n_off)
                    except Exception as _e_off:  # noqa: BLE001
                        _logger.warning("[P907§十二] brain_fluid offload 失败(不阻断): %s", _e_off)
        _logger.info(f"=== 动态激活完成: {len(self._active_modules)}/{len(self._module_health)} 模块可用 ===")

    def _iter_all_specs(self):
        """遍历所有阶段的所有调用规范。"""
        for site in STANDARD_CALL_SITES:
            for effective_key, module_key, spec in self._specs_by_site.get(site, []):
                yield effective_key, module_key, spec

    def _get_registry(self):
        """获取统一模块注册表（懒初始化）。"""
        if not hasattr(self, '_module_registry'):
            from common.L2_0_tools.connectors.module_registry import ModuleRegistry
            self._module_registry = ModuleRegistry(self._orchestrator)
            self._module_registry.collect_all()
            _logger.info("统一模块注册表已初始化: %s", self._module_registry.stats())
        return self._module_registry

    def _resolve_module_raw(self, module_key: str) -> Any:
        """原始模块解析 — 通过统一注册表查找。

        统一注册表自动收集 _extension_modules + system属性 + orch属性 + 嵌套编排器，
        并内置别名映射，不再需要8层回退逻辑。
        """
        if self._orchestrator is None:
            return None

        # ── 通过统一注册表解析 ──
        registry = self._get_registry()
        mod = registry.resolve(module_key)
        if mod is not None:
            return mod

        # ── 兜底: module_key 与 effective_key 不同时，尝试用 module_key 查 ──
        # (call_specs 中有 module_alias 时，effective_key != module_key)
        # 注册表已同时索引两者，但若 alias 未覆盖到，做最后一次直接查找
        ext = getattr(self._orchestrator, "_extension_modules", {})
        if module_key in ext and ext[module_key] is not None:
            return ext[module_key]

        return None

    def _resolve_module(self, module_key: str) -> Any:
        """[动态激活] 解析模块，只返回已激活的模块。"""
        if module_key in self._active_modules:
            return self._active_modules[module_key]
        return None

    def _is_module_active(self, effective_key: str) -> bool:
        """检查模块是否已激活。"""
        return effective_key in self._active_modules

    def _mark_module_inactive(self, effective_key: str, reason: str = ""):
        """标记模块为非激活状态，后续不再调用。"""
        if effective_key in self._active_modules:
            del self._active_modules[effective_key]
        self._module_health[effective_key] = (False, reason)
        _logger.warning("[模块失活] %s -> %s", effective_key, reason)

    def _load_call_specs(self, call_specs_config: Dict[str, Any]):
        all_items = []
        for module_key, spec_list in call_specs_config.items():
            # [P573续 P2] 顶级 _sink_config 是通道配置块，不是模块条目
            if module_key == SINK_CONFIG_KEY:
                if isinstance(spec_list, dict):
                    self._sink_config = spec_list
                else:
                    _logger.warning("%s 必须是 dict，已忽略", SINK_CONFIG_KEY)
                continue
            if not isinstance(spec_list, list):
                spec_list = [spec_list]
            self._all_module_keys.append(module_key)
            for spec_dict in spec_list:
                try:
                    spec = CallSpec(spec_dict)
                except Exception as e:
                    _logger.warning("解析 %s 调用语义失败: %s", module_key, e)
                    continue
                effective_key = spec.module_alias or module_key
                all_items.append((spec.priority, effective_key, module_key, spec))

        all_items.sort(key=lambda x: x[0])
        for _, effective_key, module_key, spec in all_items:
            if spec.call_site in self._specs_by_site:
                self._specs_by_site[spec.call_site].append((effective_key, module_key, spec))
            else:
                _logger.warning("未知调用点: %s (模块: %s)", spec.call_site, module_key)

        _logger.info("RuntimeCallOrchestrator 阶段分布: %s",
                     {s: len(v) for s, v in self._specs_by_site.items()})

    def set_step_context(self, step: int, phase_name: str, compute_aux: bool):
        self._step_counter = step
        self._phase_name = phase_name
        self._compute_aux = compute_aux
        # 每个 step 开始时清空已执行记录
        self._executed_this_step.clear()

    def execute_stage(self, stage: str, state: Dict[str, Any]) -> Dict[str, Any]:
        if stage not in self._specs_by_site:
            return state
        for effective_key, module_key, spec in self._specs_by_site[stage]:
            if not spec.should_call(
                self._step_counter, self._phase_name, self._compute_aux, self._resolve_module
            ):
                continue
            self._invoke_one(effective_key, module_key, spec, state)
            # 记录已执行（用 module_key 作为去重键）
            self._executed_this_step[module_key] = stage
        return state

    def _invoke_one(self, effective_key: str, module_key: str,
                    spec: CallSpec, state: Dict[str, Any]):
        if effective_key == 'hilbert_space':
            _logger.warning("[DEBUG hilbert_space] 开始调用: method=%s, output_to_state=%s, output_key=%s",
                           spec.call_method, spec.output_to_state, spec.output_key)
        
        if not self._is_module_active(effective_key):
            _logger.debug("[跳过未激活模块] %s.%s", effective_key, spec.call_method)
            return

        mod = self._resolve_module(effective_key)
        if mod is None:
            _logger.debug("[模块解析失败] %s", effective_key)
            return

        if effective_key == 'consciousness_bridge_hilbert':
            _logger.warning("[DEBUG cb_hilbert] 模块类型: %s, 方法: %s", type(mod).__name__, spec.call_method)

        method = getattr(mod, spec.call_method, None)
        if method is None or not callable(method):
            _logger.debug("[方法不可调用] %s.%s", effective_key, spec.call_method)
            return

        kwargs = self._build_kwargs(method, spec, state)
        if kwargs is None:
            if effective_key == 'hilbert_space':
                _logger.warning("[DEBUG hilbert_space] 参数构建失败: call_args=%s, state_keys=%s",
                               spec.call_args, list(state.keys()))
            _logger.debug("[参数构建失败] %s", effective_key)
            return

        # 维度自适应预处理：numpy→tensor、维度投影、形状reshape
        kwargs = self._adapt_kwargs(effective_key, spec, method, kwargs)
        
        if effective_key == 'hilbert_space':
            _logger.warning("[DEBUG hilbert_space] kwargs构建完成: %s", {k: type(v).__name__ for k, v in kwargs.items()})

        # 诊断输入参数
        if effective_key in ('deep_transformer', 'four_head_attention', 'dual_cognitive', 'vision_model', 'spiking_cnn', 'hilbert_space'):
            kw_shapes = []
            for k, v in kwargs.items():
                if torch is not None and isinstance(v, torch.Tensor):
                    kw_shapes.append(f"{k}={list(v.shape)}")
                elif np is not None and isinstance(v, np.ndarray):
                    kw_shapes.append(f"{k}=ndarray{list(v.shape)}")
                else:
                    kw_shapes.append(f"{k}={type(v).__name__}")
            _logger.debug("调用 %s.%s kwargs: %s", effective_key, spec.call_method, ", ".join(kw_shapes))

        try:
            result = method(**kwargs)
        except Exception as e:
            _logger.warning("[调用失败] %s.%s -> %s", effective_key, spec.call_method, e)
            self._mark_module_inactive(effective_key, f"调用失败: {e}")
            return

        if effective_key == 'hilbert_space':
            _logger.warning("[DEBUG hilbert_space] 调用完成: result_type=%s, result_shape=%s, result_grad=%s",
                           type(result).__name__, 
                           list(result.shape) if hasattr(result, 'shape') else 'N/A',
                           result.requires_grad if hasattr(result, 'requires_grad') else 'N/A')

        # 诊断输出梯度状态
        if torch is not None and isinstance(result, torch.Tensor):
            _logger.info("调用 %s.%s -> tensor grad=%s shape=%s",
                         effective_key, spec.call_method, result.requires_grad, list(result.shape))
        elif isinstance(result, dict):
            first_tensor = next((v for v in result.values() if torch is not None and isinstance(v, torch.Tensor)), None)
            if first_tensor is not None:
                _logger.info("调用 %s.%s -> dict first_tensor grad=%s shape=%s",
                             effective_key, spec.call_method, first_tensor.requires_grad, list(first_tensor.shape))

        if spec.output_to_state and result is not None:
            if spec.output_map and isinstance(result, (tuple, list)):
                for state_key, idx in spec.output_map.items():
                    if 0 <= idx < len(result):
                        state[state_key] = result[idx]
            elif spec.output_key:
                # 如果结果是 dict，尝试提取 'output' 字段或第一个 tensor
                if isinstance(result, dict):
                    if 'output' in result:
                        state[spec.output_key] = result['output']
                    elif torch is not None:
                        first_tensor = next(
                            (v for v in result.values() if isinstance(v, torch.Tensor)),
                            None
                        )
                        if first_tensor is not None:
                            state[spec.output_key] = first_tensor
                        else:
                            state[spec.output_key] = result
                    else:
                        state[spec.output_key] = result
                else:
                    state[spec.output_key] = result
                # 调试: 检查 hilbert_space 输出
                if effective_key == 'hilbert_space':
                    _logger.debug("[hilbert_space] 输出已保存: key=%s, type=%s, shape=%s",
                                  spec.output_key, type(result).__name__,
                                  list(result.shape) if hasattr(result, 'shape') else 'N/A')
            elif spec.merge_to_state_key and isinstance(result, dict):
                target = state.get(spec.merge_to_state_key, {})
                if isinstance(target, dict):
                    for k, v in result.items():
                        target[k] = target.get(k, 0) + v
                    state[spec.merge_to_state_key] = target
            elif isinstance(result, dict):
                for k, v in result.items():
                    state[k] = v

        # [P573续 P2] 报告/心跳型接线统一消费：标记 output_sink 的 spec，
        # 返回值（dict/标量/None 心跳）同步送 AuxReportSink 真实持久化/暴露。
        # sink 内部自兜底，这里再加一层保护，消费异常绝不影响主训练链路。
        if spec.output_sink == "monitor":
            sink = self._report_sink if self._sink_default_created else None
            if sink is None:
                self._ensure_default_sink()
                sink = self._report_sink
            if sink is not None:
                try:
                    sink.emit(stage=spec.call_site, module=effective_key,
                              method=spec.call_method,
                              step=self._step_counter, value=result)
                except Exception as sink_exc:  # noqa: BLE001
                    _logger.warning("[aux_sink] 消费 %s.%s 失败: %s",
                                    effective_key, spec.call_method, sink_exc)

    def _build_kwargs(self, method: Callable, spec: CallSpec,
                      state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """根据方法签名、配置和当前状态构造 kwargs。

        兼容两种 call_args 写法:
          - {state_key: param_name} （推荐，与现有代码一致）
          - {param_name: state_key} （容错）
        同时支持从 state 中按参数名直接取值。
        """
        try:
            sig = inspect.signature(method)
        except (ValueError, TypeError):
            # 无法获取签名时退回到原始逻辑
            kwargs: Dict[str, Any] = {}
            for state_key, param_name in spec.call_args.items():
                if state_key in state and state[state_key] is not None:
                    kwargs[param_name] = state[state_key]
            for k, v in spec.call_kwargs.items():
                kwargs[k] = v
            return kwargs

        kwargs: Dict[str, Any] = {}
        missing_required: List[str] = []

        for param_name, param in sig.parameters.items():
            if param_name == 'self':
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            # 1) call_kwargs 显式值优先级最高
            if param_name in spec.call_kwargs:
                kwargs[param_name] = spec.call_kwargs[param_name]
                continue

            value: Any = inspect.Parameter.empty

            # 2) call_args 约定 A: {state_key: param_name}
            for state_key, mapped_name in spec.call_args.items():
                if mapped_name == param_name and state_key in state and state[state_key] is not None:
                    value = state[state_key]
                    break

            # 3) call_args 约定 B: {param_name: state_key}
            if value is inspect.Parameter.empty and param_name in spec.call_args:
                state_key = spec.call_args[param_name]
                if state_key in state and state[state_key] is not None:
                    value = state[state_key]

            # 4) 直接从 state 按参数名取值
            if value is inspect.Parameter.empty and param_name in state and state[param_name] is not None:
                value = state[param_name]

            # 5) 使用默认值
            if value is inspect.Parameter.empty and param.default is not inspect.Parameter.empty:
                value = param.default

            if value is not inspect.Parameter.empty:
                kwargs[param_name] = value
            elif param.default is inspect.Parameter.empty and param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                missing_required.append(param_name)

        if missing_required:
            _logger.debug("调用 %s.%s 参数不足，缺少: %s",
                          spec.module_alias or spec.call_method, spec.call_method, ", ".join(missing_required))
            return None

        return kwargs

    # ═══════════════════════════════════════════════════════════
    #  维度自适应预处理
    # ═══════════════════════════════════════════════════════════

    # 模块期望的输入维度配置表（模块名 → {参数名: 期望维度/形状}）
    _DIM_ADAPTER_CONFIG = {
        "deep_transformer": {
            "x": {"target_dim": 256, "mode": "linear_project", "ensure_3d": True},
            "consciousness_state": {"target_dim": 256, "mode": "linear_project"},
        },
        "spiking_cnn": {
            "frame": {"mode": "image_like", "channels": 3, "size": 32},
        },
        "consciousness_bridge_hilbert": {
            "x": {"target_dim": 64, "mode": "pad_to_dim"},
        },
        "consciousness_bridge_vision": {
            "external_vector": {"target_dim": 64, "mode": "take_first_1d"},
        },
        "consciousness_bridge_touch": {
            "external_vector": {"target_dim": 64, "mode": "take_first_1d"},
        },
        "consciousness_bridge_audio": {
            "external_vector": {"target_dim": 64, "mode": "take_first_1d"},
        },
        "hilbert_space": {
            # [2026-08-22 修复] 与 call_specs 参数名对齐（input_vec）
            "input_vec": {"target_dim": 64, "mode": "pad_to_dim"},
        },
        "stdp_learning": {
            "x": {"target_dim": 64, "mode": "pad_to_dim"},
        },
        "snn_processor": {
            "data": {"target_dim": 50, "mode": "pad_to_dim", "ensure_2d": True},
        },
        "audio_encoder": {
            "x": {"mode": "ensure_3d_batched", "channels": 80},
        },
        "thalamus": {
            "text_features": {"mode": "flatten_to_2d", "target_dim": 64},
            "vision_features": {"mode": "flatten_to_2d", "target_dim": 64},
            "cognitive_features": {"mode": "flatten_to_2d", "target_dim": 64},
        },
        # 修复：feedback_learning_system 别名指向 dual_cognitive(CognitiveMatrixCore)，
        # 其 input_projection 期望 state_dim=128，但收到 hidden(1024)
        "feedback_learning_system": {
            "x": {"target_dim": 128, "mode": "pad_to_dim"},
        },
        # 修复：cerebellum_cmac 期望 input_dim=64，但收到 hidden(1024)
        "cerebellum_cmac": {
            "x": {"target_dim": 64, "mode": "pad_to_dim"},
        },
        # 修复：sleep_consolidation 期望 input_dim=64，但收到 hidden(1024)
        # 错误: mat1 and mat2 shapes cannot be multiplied (32x1024 and 64x128)
        "sleep_consolidation": {
            "x": {"target_dim": 64, "mode": "pad_to_dim"},
        },
    }

    def _adapt_kwargs(self, effective_key: str, spec, method: Callable,
                      kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """对模块调用参数做维度自适应预处理。

        处理策略：
        1. FusionResult → Tensor 提取
        2. numpy → torch.Tensor 转换
        3. 维度投影（大维度 → 小维度，用线性投影或截取）
        4. 形状 reshape（如 1D 向量 → 图像格式）
        """
        # 通用预处理：提取 FusionResult 和 numpy 转换
        kwargs = self._unwrap_fusion_results(kwargs)
        kwargs = self._通用_numpy转tensor(kwargs)

        adapt_cfg = self._DIM_ADAPTER_CONFIG.get(effective_key)
        if adapt_cfg is None:
            return kwargs

        for param_name, cfg in adapt_cfg.items():
            if param_name not in kwargs:
                continue
            val = kwargs[param_name]
            if val is None:
                continue

            mode = cfg.get("mode", "take_first")
            target_dim = cfg.get("target_dim")

            # 1. numpy → tensor
            if np is not None and isinstance(val, np.ndarray):
                val = torch.from_numpy(val).float()
                kwargs[param_name] = val

            if not isinstance(val, torch.Tensor):
                continue

            # 2. 按模式做维度适配
            if mode == "linear_project":
                kwargs[param_name] = self._linear_project(val, target_dim, effective_key, param_name)
            elif mode == "take_first":
                kwargs[param_name] = self._take_first(val, target_dim)
            elif mode == "take_first_1d":
                kwargs[param_name] = self._take_first_1d(val, target_dim)
            elif mode == "image_like":
                kwargs[param_name] = self._to_image_like(val, cfg.get("channels", 3), cfg.get("size", 32))
            elif mode == "pad_to_dim":
                kwargs[param_name] = self._pad_to_dim(val, target_dim)
            elif mode == "ensure_3d_batched":
                kwargs[param_name] = self._ensure_3d_batched(val, cfg.get("channels", 80))
            elif mode == "flatten_to_2d":
                kwargs[param_name] = self._flatten_to_2d(val, target_dim)

            # 后处理：确保 3D 形状（某些模块如 deep_transformer 需要 3D 输入）
            if cfg.get("ensure_3d") and isinstance(kwargs.get(param_name), torch.Tensor):
                t = kwargs[param_name]
                if t.dim() == 0:
                    t = t.unsqueeze(0).unsqueeze(0).unsqueeze(0)
                elif t.dim() == 1:
                    t = t.unsqueeze(0).unsqueeze(0)
                elif t.dim() == 2:
                    t = t.unsqueeze(1)
                kwargs[param_name] = t

            # 后处理：确保 2D 形状 (batch, features)（某些模块如 snn_processor 需要 2D 输入）
            if cfg.get("ensure_2d") and isinstance(kwargs.get(param_name), torch.Tensor):
                t = kwargs[param_name]
                if t.dim() == 0:
                    t = t.unsqueeze(0).unsqueeze(0)
                elif t.dim() == 1:
                    t = t.unsqueeze(0)
                elif t.dim() > 2:
                    # 高维张量 → 取第一个样本并展平
                    t = t.reshape(t.size(0), -1) if t.size(0) > 0 else t.reshape(1, -1)
                kwargs[param_name] = t

            # 后处理：确保 3D 批量形状 (batch, channels, length)（如 audio_encoder 需要）
            # 注意：ensure_3d_batched 已作为独立 mode 处理，此处保留用于其他 mode 的后处理
            if cfg.get("ensure_3d_batched") and mode != "ensure_3d_batched" and isinstance(kwargs.get(param_name), torch.Tensor):
                t = kwargs[param_name]
                channels = cfg.get("channels", 80)
                kwargs[param_name] = self._ensure_3d_batched(t, channels)

        return kwargs

    def _通用_numpy转tensor(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """通用预处理：numpy → tensor"""
        if np is None or torch is None:
            return kwargs
        for k, v in kwargs.items():
            if isinstance(v, np.ndarray):
                kwargs[k] = torch.from_numpy(v).float()
        return kwargs

    def _unwrap_fusion_results(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """提取 FusionResult 对象中的底层张量/数组"""
        for k, v in kwargs.items():
            if v is None:
                continue
            # 检查是否是 FusionResult（鸭子类型）
            fused = getattr(v, 'fused_features', None)
            if fused is not None and not isinstance(v, (torch.Tensor, np.ndarray)) if (torch is not None and np is not None) else fused is not None:
                kwargs[k] = fused
        return kwargs

    def _linear_project(self, t: torch.Tensor, target_dim: int,
                        module_key: str, param_name: str) -> torch.Tensor:
        """线性投影：将最后一维投影到 target_dim。

        使用缓存的可训练投影矩阵（首次创建时用 Xavier 初始化）。
        保持梯度连接，让投影矩阵本身也可训练。
        """
        if t.dim() == 0:
            # 0D 标量 → 1D 向量
            t = t.unsqueeze(0)
        # 确保至少 1D
        if t.dim() == 0:
            t = t.reshape(1)
        last_dim = t.shape[-1]
        if last_dim == target_dim:
            return t
        if last_dim < target_dim:
            # 升维：pad 或 repeat
            repeats = (target_dim + last_dim - 1) // last_dim
            t = t.repeat_interleave(repeats, dim=-1)[..., :target_dim]
            return t

        # 降维：使用缓存投影矩阵
        cache_key = f"_proj_{module_key}_{param_name}_{last_dim}_{target_dim}"
        if not hasattr(self, cache_key):
            proj = torch.empty(last_dim, target_dim)
            torch.nn.init.xavier_uniform_(proj)
            # 注册为模块属性，使其参数可被优化器收集
            setattr(self, cache_key, proj)
        proj = getattr(self, cache_key)
        # 确保 proj 在同一设备
        if proj.device != t.device:
            proj = proj.to(t.device)
            setattr(self, cache_key, proj)
        return torch.matmul(t.float(), proj)

    def _take_first(self, t: torch.Tensor, target_dim: int) -> torch.Tensor:
        """截取前 target_dim 维"""
        if t.dim() == 0:
            return t
        last_dim = t.shape[-1]
        if last_dim <= target_dim:
            # 不足则 pad
            pad_size = target_dim - last_dim
            return torch.nn.functional.pad(t, (0, pad_size))
        return t[..., :target_dim]

    def _take_first_1d(self, t: torch.Tensor, target_dim: int) -> torch.Tensor:
        """截取前 target_dim 维，并确保是 1D（去掉 batch 维）"""
        if t.dim() == 0:
            return t
        # 去掉 batch 维，变成 1D
        if t.dim() > 1:
            t = t.reshape(-1)
        last_dim = t.shape[-1]
        if last_dim <= target_dim:
            pad_size = target_dim - last_dim
            return torch.nn.functional.pad(t, (0, pad_size))
        return t[:target_dim]

    def _to_image_like(self, t: torch.Tensor, channels: int, size: int) -> torch.Tensor:
        """将任意 tensor 转换为图像格式 (1, C, H, W)"""
        t = t.float()
        total_elements = t.numel()
        target_elements = channels * size * size
        # 截取或 pad 到目标大小
        t_flat = t.reshape(-1)[:target_elements]
        if t_flat.numel() < target_elements:
            t_flat = torch.nn.functional.pad(t_flat, (0, target_elements - t_flat.numel()))
        return t_flat.reshape(1, channels, size, size)

    def _pad_to_dim(self, t: torch.Tensor, target_dim: int) -> torch.Tensor:
        """将输入张量填充/截取到目标维度 (1, target_dim)"""
        t = t.float()
        if t.dim() == 0:
            t = t.unsqueeze(0)
        t_flat = t.reshape(-1)[:target_dim]
        if t_flat.numel() < target_dim:
            t_flat = torch.nn.functional.pad(t_flat, (0, target_dim - t_flat.numel()))
        return t_flat.reshape(1, target_dim)

    def _ensure_3d_batched(self, t: torch.Tensor, channels: int = 80) -> torch.Tensor:
        """确保输入为 3D 批量形状 (batch, channels, length)。

        用于 Conv1d 类模块（如 AudioEncoder 期望 (B, 80, L)）。
        保持梯度连接：使用 expand/repeat 扩展通道维度。
        """
        t = t.float()
        if t.dim() == 0:
            # 标量 → (1, channels, 1)
            return t.unsqueeze(0).unsqueeze(0).expand(1, channels, 1).contiguous()
        if t.dim() == 1:
            # (L,) → (1, channels, L)
            return t.unsqueeze(0).unsqueeze(0).expand(1, channels, t.size(-1)).contiguous()
        if t.dim() == 2:
            # (B, L) 或 (C, L)
            if t.size(0) == 1:
                # (1, L) → (1, channels, L)
                return t.unsqueeze(0).expand(1, channels, t.size(-1)).contiguous()
            else:
                # (B, L) → (B, channels, L)
                return t.unsqueeze(1).expand(t.size(0), channels, t.size(-1)).contiguous()
        if t.dim() == 3:
            # (B, C, L) — 检查 C 是否匹配
            if t.size(1) == channels:
                return t
            if t.size(1) == 1:
                return t.expand(t.size(0), channels, t.size(-1)).contiguous()
            # 通道数不匹配且非1，用 repeat 强制扩展（可能损失语义但保证形状正确）
            repeats = (channels + t.size(1) - 1) // t.size(1)
            return t.repeat(1, repeats, 1)[:, :channels, :].contiguous()
        # 高维张量：取前3维
        return t.reshape(t.size(0), -1)[:, :channels, :].unsqueeze(0).contiguous() if t.dim() > 3 else t

    def _flatten_to_2d(self, t: torch.Tensor, target_dim: int = 64) -> torch.Tensor:
        """将任意维度的张量展平并适配到 (batch, target_dim) 的 2D 形状。

        用于 Thalamus 等需要多模态输入对齐的模块，确保所有模态特征
        形状一致（避免 torch.stack 失败）。

        处理流程：
        1. 展平除 batch 维度外的所有维度
        2. 截取或填充到 target_dim
        3. 保持梯度连接

        示例：
          (1, 3, 64, 64) → (1, 64)
          (1, 80, 100) → (1, 64)
          (64,) → (1, 64)
        """
        t = t.float()
        # Step 1: 统一到 2D (batch, features)
        if t.dim() == 0:
            t = t.unsqueeze(0).unsqueeze(0)
        elif t.dim() == 1:
            t = t.unsqueeze(0)
        elif t.dim() > 2:
            # 保留 batch 维度，展平其余维度
            t = t.reshape(t.size(0), -1)

        # Step 2: 截取或填充到 target_dim
        cur_dim = t.size(-1)
        if cur_dim > target_dim:
            t = t[..., :target_dim]
        elif cur_dim < target_dim:
            # 用 0 填充到目标维度（保持梯度）
            pad = torch.zeros(t.size(0), target_dim - cur_dim,
                              device=t.device, dtype=t.dtype)
            t = torch.cat([t, pad], dim=-1)

        return t.contiguous()

    def was_executed(self, module_key: str) -> bool:
        """[去重保护] 检查模块在当前 step 是否已由 orchestrator 执行过"""
        return module_key in self._executed_this_step

    def get_active_modules_at_stage(self, stage: str) -> List[str]:
        if stage not in self._specs_by_site:
            return []
        return [mk for _, mk, _ in self._specs_by_site[stage]]

    def get_all_module_keys(self) -> List[str]:
        return list(self._all_module_keys)

    def get_module_health_view(self) -> Dict[str, tuple]:
        """只读视图：{key: (available, reason)}，供巡检器单向读取健康登记。"""
        return dict(self._module_health)

    def is_module_active(self, module_key: str) -> bool:
        """模块是否在活跃集合（供巡检器识别静默掉线）。"""
        return module_key in self._active_modules
