# -*- coding: utf-8 -*-
"""
WholeBrainSystemStatusMixin — 天道系统状态/健康报告扩展（P168 拆分）

定位：从 WholeBrainSystem 主类拆分出的"状态与健康"方法组：
  - get_status：系统状态报告（自动发现组件 + 模型架构 + 初始化进度）
  - _count_modules / _run_initial_module_scan：模块计数与初始扫描
  - health：健康报告

设计约束（P168 Mixin 规范，≤500 行）：
  - 只提供方法，不持有状态；所有属性经 self.* 访问（由主类 __init__ 初始化）。
  - _logger 为模块级 logger（与原 whole_brain_system 一致风格）。
  - 仅移动方法体，不改变任何业务逻辑；方法仍可经继承链在 WholeBrainSystem 实例上调用。
"""
from __future__ import annotations
import logging
from typing import Any, Dict

_logger = logging.getLogger(__name__)


class WholeBrainSystemStatusMixin:
    """状态/健康报告 Mixin — 供 WholeBrainSystem 多继承使用。"""

    def get_status(self) -> Dict[str, Any]:
        """系统状态报告 — 自动发现全部已初始化组件 + 模型架构 + 初始化进度"""
        status: Dict[str, Any] = {
            'registered_modules': self._count_modules(),
            'is_ready': getattr(self, 'is_ready', False),
            'fully_ready': getattr(self, 'is_fully_ready', False),
        }

        # ── 自动发现所有已初始化组件 ──
        # 遍历 WholeBrainSystem.__dict__ 中所有非私有、非函数属性
        # 根据 _system_mount.yaml 的 attr/target 字段匹配
        discovered = {}
        _skip_attrs = {
            '_initialized', '_phase1_start', '_phase2_start', '_pending_steps',
            '_last_health_score', '_logger', '_instance', '_init_progress',
            '_init_completed_steps', '_init_failed_steps', '_init_sorted_steps',
            '_init_phase2_complete', '_init_engine', '_depth_groups',
            '_phase2_thread', '_hud', '_startup_report', '_startup_executed',
            '_startup_skipped', '_phase2_error', '_global_timeout',
            '_log_refinery_thread', '_ready_event',
        }
        for attr_name, attr_val in self.__dict__.items():
            if attr_name.startswith('_') or attr_name in _skip_attrs:
                continue
            if callable(attr_val):
                continue
            if attr_val is not None:
                discovered[attr_name] = True
            else:
                discovered[attr_name] = False

        status['components'] = discovered
        status['components_ready'] = sum(1 for v in discovered.values() if v)
        status['components_total'] = len(discovered)

        # ── 模型架构 ──
        model_arch = getattr(self, 'model_architecture', None)
        if model_arch and hasattr(model_arch, 'layers'):
            total_params = 0
            try:
                for m in model_arch.layers.values():
                    if isinstance(m, (list, tuple)):
                        for v in m:
                            if hasattr(v, 'parameters') and callable(v.parameters):
                                try:
                                    total_params += sum(p.numel() for p in v.parameters()
                                                      if hasattr(p, 'numel'))
                                except Exception as e:
                                    _logger.debug("module scan skip: %s", e)
            except Exception as e:
                _logger.debug("module scan skip: %s", e)
            status['model_architecture'] = {
                'layers': len(model_arch.layers),
                'modules': sum(len(v) for v in model_arch.layers.values() if isinstance(v, (list, tuple))),
                'layer_names': list(model_arch.layers.keys()),
                'total_params': total_params,
            }
        else:
            status['model_architecture'] = {'built': False}

        # ── 初始化进度 ──
        status['init_progress'] = {
            'phase1_done': True,
            'phase2_done': self._init_phase2_complete,
            'steps_completed': len(self._init_completed_steps),
            'steps_failed': len(self._init_failed_steps),
            'steps_total': len(self._init_sorted_steps),
            'failed_names': self._init_failed_steps[-10:] if self._init_failed_steps else [],
        }

        # ── 额外的运行时状态 ──
        status['deployment_tier'] = (
            self.deployment_tier.tier_name
            if getattr(self, 'deployment_tier', None) and hasattr(self.deployment_tier, 'tier_name')
            else 'unknown'
        )
        status['auto_train'] = (
            getattr(getattr(self, 'learn_orchestrator', None), '_auto_train_running', False)
            if getattr(self, 'learn_orchestrator', None) else False
        )
        status['physical_trainer'] = {
            'active': getattr(self, 'physical_trainer', None) is not None,
            'running': getattr(getattr(self, 'physical_trainer', None), 'running', False),
        }

        # [P607 依赖分层] 降级服务清单：L1 注册未激活 / L2 默认未进启动链的外围模块。
        # 前端控制台据此可见"哪些外围服务降级了"，与 P604 alive.detail.proven 对齐。
        status['degraded_services'] = list(getattr(self, '_degraded_services', []) or [])
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = ((load_yaml_config("component_registry") or {}).get("layering") or {})
            status['layering'] = {
                'enabled': bool(_lay.get('enabled', False)),
                'enable_native': bool(_lay.get('enable_native', False)),
                'degraded_count': len(status['degraded_services']),
            }
        except Exception:  # noqa: BLE001 — 状态报告自身不阻断
            status['layering'] = {'enabled': False, 'enable_native': False,
                                  'degraded_count': len(status['degraded_services'])}

        # [P624] 训练触发段：自主触发最近记录 + 数据门计数
        try:
            from common.L4_0_engines.training.loop.train_inference_loop_engine import (
                TrainInferenceLoopEngine)
            _lt = TrainInferenceLoopEngine.last_trigger
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                get_shared_data_buffer)
            _buf = get_shared_data_buffer()
            status['training_trigger'] = {
                'last_trigger': _lt.get('last_trigger'),
                'reason': _lt.get('reason'),
                'steps': _lt.get('steps'),
                'duration_s': _lt.get('duration_s'),
                'run_id': _lt.get('run_id'),
                'source': _lt.get('source'),
                'data_gate': {
                    'buffer_writes': _buf.stats().get('write_count', 0),
                    'open': bool(_lt.get('data_gate_open', False)),
                },
            }
        except Exception:  # noqa: BLE001
            status['training_trigger'] = {}

        return status

    def _count_modules(self) -> int:
        try:
            return len(getattr(self.module_registry, 'list_all', lambda: [])())
        except Exception:
            return 0

    def _run_initial_module_scan(self):
        # [P561-循环解] getattr 防崩：module_scanner 未装配时跳过（同 memory_distiller 模式）
        if getattr(self, "module_scanner", None) is None:
            return
        try:
            if isinstance(self.module_scanner, dict):
                self._logger.info(
                    "   📋 模块扫描: 模型模块=%d",
                    self.module_scanner.get("model_modules", 0))
                return
            report = self.module_scanner.scan_and_register(dry_run=False)
            self._logger.info(
                "   📋 模块扫描: 文件=%d 已注册=%d 新增=%d",
                report.total_files, report.already_registered, report.newly_registered,
            )
        except Exception as e:
            self._logger.info("   ⚠️ 模块扫描跳过: %s", str(e)[:60])

    def health(self):
        try:
            from common.L4_0_engines.infra.module_collection.module_registry.health.reporter import get_health_reporter
            hr = getattr(self, '_health_reporter', None) or get_health_reporter()
            hr.print_health()
        except Exception as e:
            self._logger.warning("健康报告获取失败: %s", e)

    def _resolve_brain_soul_readonly(self):
        """[P1038] 全脑模型魂只读兜底解析 — P907 红线：只读 getter，严禁装配/权重加载。

        背景：魂由 SystemOrchestrator 经 P142 桥接持有（BrainSoulAdapter._brain_soul /
        orchestrator._brain_soul），但未挂到 WholeBrainSystem 实例属性（无 P758 挂载日志）
        → chat() 三条持有者路径全落空 → 对外 502「全脑模型魂未就绪」。
        本方法只做纯读：CognitiveModelRegistry.get / get_orchestrator 单例 + _awake 守卫；
        禁止 awaken()/initialize()/SystemModelBridge 构建入口（反面教材 brain.py _get_brain_soul）。
        返回裸魂本体而非 adapter：adapter.think 标准化键表漏 text_output，
        裸魂 think 的 text_output/concept_text 由 chat() 键表直接消费。
        局部 import 防顶层循环（L5_1 → L3_0_base 下行依赖，合规）。
        """
        try:
            from common.L3_0_base.models_cognitive.cognitive_model_interface import (
                CognitiveModelRegistry)
            adapter = CognitiveModelRegistry.get("brain")
            soul = getattr(adapter, "_brain_soul", None)
            if (soul is not None and getattr(soul, "_awake", False)
                    and hasattr(soul, "think")):
                return soul
        except Exception as e:
            _logger.debug("_resolve_brain_soul_readonly 操作失败: %s", e)
        try:
            from common.L3_0_base.base.module.system_registry import get_orchestrator
            soul = getattr(get_orchestrator(), "_brain_soul", None)
            if (soul is not None and getattr(soul, "_awake", False)
                    and hasattr(soul, "think")):
                return soul
        except Exception as e:
            _logger.debug("_resolve_brain_soul_readonly 操作失败: %s", e)
        return None
