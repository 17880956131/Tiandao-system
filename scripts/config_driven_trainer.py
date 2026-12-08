# -*- coding: utf-8 -*-
# ⚠️ [P360] DEPRECATED — 训练孤岛，已废弃
# 请使用统一入口: main.py --train-steps 30（配置已统一到 unified_training.yaml）
# 本脚本仅保留用于历史参考，将在后续版本删除
"""配置驱动训练器 — 让配置文件真正生效

核心目标：
1. 从 call_specs.yaml 加载调用语义
2. 从 wiring_rules.yaml 加载模块连接规则
3. 从 unified_training.yaml 加载损失配置
4. 替换 start.py 中的硬编码训练循环

架构：
  配置文件 → RuntimeOrchestrator → 按阶段调用模块
"""

import sys
import time
import torch
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

import logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
_log = logging.getLogger("ConfigDrivenTrainer")

from scripts.scheduler_integration_mixin import SchedulerIntegrationMixin
from common.L4_0_engines.infra.component_set.component_registry import ComponentRegistry


class ConfigDrivenTrainer(SchedulerIntegrationMixin):
    """配置驱动训练器"""

    def __init__(self):
        self.call_specs: Dict[str, Any] = {}
        self.wiring_rules: List[Dict[str, Any]] = []
        self.training_config: Dict[str, Any] = {}
        
        self.modules: Dict[str, Any] = {}
        self.orchestrator = None
        self.optimizer = None
        self.scheduler = None
        
        self._phase_order = ["encode_pre", "forward_core", "cognitive_post", 
                           "aux_post", "loss_compute"]

        # [P338] 初始化三个调度器组件
        self._init_scheduler_components()

    def load_config(self):
        """加载所有配置文件"""
        _log.info("\n" + "═" * 70)
        _log.info("  加载配置文件")
        _log.info("═" * 70)

        # 1. 加载 call_specs.yaml
        call_specs_path = PROJECT_ROOT / "configs" / "wiring" / "call_specs.yaml"
        if call_specs_path.exists():
            with open(call_specs_path, 'r', encoding='utf-8') as f:
                self.call_specs = yaml.safe_load(f)
            module_count = len(self.call_specs)
            _log.info(f"  ✅ call_specs.yaml: {module_count}个模块的调用语义")
        else:
            _log.warning(f"  ❌ call_specs.yaml 不存在")

        # 2. 加载 wiring_rules.yaml
        wiring_rules_path = PROJECT_ROOT / "configs" / "wiring" / "wiring_rules.yaml"
        if wiring_rules_path.exists():
            with open(wiring_rules_path, 'r', encoding='utf-8') as f:
                self.wiring_rules = yaml.safe_load(f)
            rule_count = len(self.wiring_rules)
            _log.info(f"  ✅ wiring_rules.yaml: {rule_count}条接线规则")
        else:
            _log.warning(f"  ❌ wiring_rules.yaml 不存在")

        # 3. 加载 unified_training.yaml
        training_config_path = PROJECT_ROOT / "configs" / "unified_training.yaml"
        if training_config_path.exists():
            with open(training_config_path, 'r', encoding='utf-8') as f:
                self.training_config = yaml.safe_load(f)
            _log.info(f"  ✅ unified_training.yaml: v{self.training_config.get('version', '?')}")
        else:
            _log.warning(f"  ❌ unified_training.yaml 不存在")

    def discover_modules(self):
        """从系统中发现已实例化的模块"""
        _log.info("\n[模块发现] 从系统中获取已实例化模块...")

        # 从 IntegrationOrchestrator 获取
        try:
            from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
            orchestrator = IntegrationOrchestrator.get_instance()
            if orchestrator is not None and hasattr(orchestrator, 'modules'):
                self.modules.update(orchestrator.modules)
                _log.info(f"  ✅ 从Orchestrator发现 {len(orchestrator.modules)} 个模块")
        except Exception as e:
            _log.debug(f"  ⚠️ Orchestrator方式失败: {e}")

        # 从意识守护进程获取
        try:
            from common.L4_0_engines.cognitive.consciousness.variants.daemon import ConsciousnessDaemon
            daemon = ConsciousnessDaemon()
            daemon.build()
            
            # 注册核心组件，同时建立配置名称映射
            core_components = {
                'H': 'hilbert_space',
                'hub': 'concept_hub',
                'matrix': 'cognitive_matrix',
                '_language_hub': 'language_hub'
            }
            
            for attr_name, config_name in core_components.items():
                obj = getattr(daemon, attr_name, None)
                if obj is not None:
                    # 双重注册：实际名称 + 配置名称
                    self.modules[f"daemon_{attr_name}"] = obj
                    self.modules[config_name] = obj
            
            _log.info(f"  ✅ 从Daemon发现核心组件 (已映射到配置名称)")
        except Exception as e:
            _log.debug(f"  ⚠️ Daemon方式失败: {e}")

        # 从系统扩展模块获取
        try:
            from common.L5_1_system.whole_brain_system import WholeBrainSystem
            system = WholeBrainSystem()
            if hasattr(system, '_extension_modules'):
                for ext_name, ext_mod in system._extension_modules.items():
                    if ext_mod is not None:
                        self.modules[ext_name] = ext_mod
                        # 尝试解析配置名称映射
                        config_name = self._resolve_config_name(ext_name)
                        if config_name:
                            self.modules[config_name] = ext_mod
                _log.info(f"  ✅ 从系统扩展发现 {len(system._extension_modules)} 个模块")
        except Exception as e:
            _log.debug(f"  ⚠️ 系统扩展方式失败: {e}")

    def _resolve_config_name(self, module_name: str) -> Optional[str]:
        """将实际模块名解析为配置文件中的标准名称"""
        # 名称映射表
        name_map = {
            'hippocampus': ['hippocampus', 'memory_system', 'episodic_memory'],
            'dopamine': ['dopamine', 'reward_system', 'motivation'],
            'thalamus': ['thalamus', 'gating_system'],
            'basal_ganglia': ['basal_ganglia', 'action_selection'],
            'cerebellum': ['cerebellum', 'motor_refinement'],
            'motor_cortex': ['motor_cortex', 'motor_planning'],
            'visual_cortex': ['visual_cortex', 'vision_system'],
            'auditory_cortex': ['auditory_cortex', 'audio_system'],
            'cognitive_matrix': ['cognitive_matrix', 'cognition_core'],
            'hilbert_space': ['hilbert_space', 'consciousness_space'],
            'language_hub': ['language_hub', 'language_system', 'nlg'],
            'knowledge_graph': ['knowledge_graph', 'knowledge_base'],
            'amygdala': ['amygdala', 'emotion_system'],
        }
        
        lower_name = module_name.lower()
        for config_name, aliases in name_map.items():
            if any(alias in lower_name for alias in aliases):
                return config_name
        return None

    def auto_discover_components(self):
        "[P339] 配置驱动的自动组件发现：读取module_registry配置 → 自动导入 → 自动注册！"
        _log.info("\n[自动组件发现] 读取module_registry配置，自动导入组件...")

        import os
        import re
        import yaml
        import importlib

        # 1. 按照金字塔分层顺序，扫描所有有@component装饰器的文件（代码级自动注册）
        # 导入顺序：从下到上，避免循环导入
        layer_order = [
            "L0_0_adapters",
            "L1_0_definitions",
            "L2_0_tools",
            "L3_0_base",
            "L4_0_engines",
            "L4_1_models",
            "L5_0_core",
            "L5_1_system",
            "L5_2_services",
        ]

        component_files = []
        src_dir = "src/common"

        for layer in layer_order:
            layer_dir = os.path.join(src_dir, layer)
            if not os.path.isdir(layer_dir):
                continue

            layer_files = []
            for root, dirs, files in os.walk(layer_dir):
                for file in files:
                    if file.endswith(".py") and not file.startswith("_"):
                        file_path = os.path.join(root, file)
                        try:
                            with open(file_path, 'r', encoding='utf-8') as f:
                                content = f.read()
                                if re.search(r'^@component\(', content, re.MULTILINE):
                                    rel_path = os.path.relpath(file_path, src_dir)
                                    module_path = rel_path.replace(os.sep, '.').replace('.py', '')
                                    layer_files.append(module_path)
                        except Exception as e:
                            _log.debug("auto_discover_components 操作失败: %s", e)

            component_files.extend(layer_files)
            _log.info(f"  🔍 {layer}: 找到{len(layer_files)}个有@component装饰器的文件")

        _log.info(f"  🔍 代码级：总共扫描到{len(component_files)}个有@component装饰器的文件")

        # 2. 再读取module_registry配置文件（配置级自动注册）
        config_dir = "configs/model/module_registry"
        try:
            from common.L3_0_base.config.config_router import get_config_path
            indexed = get_config_path("module_registry", required=False)
            if indexed:
                config_dir = os.path.dirname(indexed)
        except Exception as e:
            _log.debug("auto_discover_components 操作失败: %s", e)
        config_component_files = []

        if os.path.isdir(config_dir):
            for root, dirs, files in os.walk(config_dir):
                for file in files:
                    if file.endswith(".yaml"):
                        config_path = os.path.join(root, file)
                        try:
                            with open(config_path, 'r', encoding='utf-8') as f:
                                config = yaml.safe_load(f)
                            # 递归找所有有file字段的组件
                            def find_components(obj):
                                if isinstance(obj, dict):
                                    if 'file' in obj and 'class' in obj:
                                        # 找到了一个组件配置
                                        file_path = obj['file']
                                        if file_path.startswith('src/') or file_path.startswith('src\\'):
                                            # 转换为模块路径
                                            rel_path = file_path.replace('src/', '').replace('src\\', '')
                                            module_path = rel_path.replace('/', '.').replace('\\', '.').replace('.py', '')
                                            config_component_files.append(module_path)
                                    else:
                                        for v in obj.values():
                                            find_components(v)
                                elif isinstance(obj, list):
                                    for item in obj:
                                        find_components(item)
                            find_components(config)
                        except Exception as e:
                            _log.debug("auto_discover_components 操作失败: %s", e)

        _log.info(f"  📋 配置级：从module_registry读取到{len(config_component_files)}个组件配置")

        # 3. 合并两个来源，去重
        all_files = list(set(component_files + config_component_files))
        _log.info(f"  📊 合并后共{len(all_files)}个组件文件待导入")

        # 4. 自动导入所有文件，触发@component装饰器注册
        imported_count = 0
        for module_path in all_files:
            try:
                importlib.import_module(module_path)
                imported_count += 1
            except Exception as e:
                _log.debug(f"  ⚠️ 导入{module_path}失败: {e}")

        _log.info(f"  ✅ 成功导入{imported_count}个组件文件")

        # 5. 获取全局注册表，查看所有已注册组件
        registry = ComponentRegistry.get_instance()
        all_entries = registry.list_all()
        registered_count = len(all_entries)
        _log.info(f"  📋 ComponentRegistry里共{registered_count}个已注册组件")

        # 6. 把所有组件加到self.modules里
        added_count = 0
        for entry in all_entries:
            name = entry.name
            if name not in self.modules:
                try:
                    component_instance = entry.cls()
                    self.modules[name] = component_instance
                    added_count += 1
                except Exception as e:
                    _log.debug(f"  ⚠️ 组件{name}实例化失败: {e}")

        _log.info(f"  ✅ 自动发现完成：新增{added_count}个组件，共{len(self.modules)}个")

    def build_orchestrator(self):
        """构建运行时编排器"""
        _log.info("\n[编排器构建] 根据配置创建运行时编排器...")

        # [P339] 先自动发现所有组件
        self.auto_discover_components()

        # 创建简单的配置驱动编排器
        self.orchestrator = ConfigOrchestrator(self.call_specs, self.wiring_rules)
        self.orchestrator.register_modules(self.modules)

        # 创建优化器
        all_params = []
        for name, mod in self.modules.items():
            if hasattr(mod, 'parameters') and callable(getattr(mod, 'parameters', None)):
                try:
                    params = list(mod.parameters())
                    all_params.extend(params)
                except Exception as e:
                    _log.debug("build_orchestrator 操作失败: %s", e)

        if all_params:
            lr = self.training_config.get('orchestrator', {}).get('lr', 1e-4)
            self.optimizer = torch.optim.AdamW(all_params, lr=lr)
            
            # 从配置读取调度器参数
            t_max = self.training_config.get('orchestrator', {}).get('max_steps', 100)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=t_max
            )
            _log.info(f"  ✅ 优化器: AdamW + CosineAnnealing, 参数: {sum(p.numel() for p in all_params):,}")
        else:
            _log.warning("  ❌ 没有找到可训练参数")

    def train_step(self, step: int) -> Dict[str, Any]:
        """按配置定义的阶段执行训练"""
        state = {
            'step_num': step,
            'hidden': None,
            'sensory_context': torch.randn(1, 256),
            'audio_context': torch.randn(1, 128),
            'loss': {},
            'output': {}
        }

        # [P338] 训练前钩子：判断要不要训练
        if not self.pre_train_step_hook(step):
            return {
                'total_loss': 0.0,
                'losses': {},
                'skipped': True,
                'reason': '调度器判断不需要训练'
            }

        # [P338] 做梦检查钩子
        is_dreaming = self.dream_check_hook(step)

        # 按配置定义的阶段顺序执行
        for phase in self._phase_order:
            self.orchestrator.execute_phase(phase, state)

        # 计算总损失（按 unified_training.yaml 配置的权重）
        total_loss = None
        loss_weights = self.training_config.get('loss_weights', {})
        
        for loss_name, loss_val in state['loss'].items():
            if isinstance(loss_val, torch.Tensor):
                weight = loss_weights.get(loss_name, 1.0)
                weighted_loss = loss_val * weight
                if total_loss is None:
                    total_loss = weighted_loss.clone()
                else:
                    total_loss = total_loss + weighted_loss

        # 反向传播
        if total_loss is not None and self.optimizer is not None:
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()

        # [P338] 训练后钩子：做量化压缩
        self.post_train_step_hook(step)

        return {
            'total_loss': float(total_loss.item()) if total_loss is not None else 0.0,
            'losses': {k: float(v.item()) if isinstance(v, torch.Tensor) else 0.0
                       for k, v in state['loss'].items()},
            'step': step
        }

    def train(self, steps: int = 50, log_interval: int = 10):
        """执行配置驱动的训练"""
        _log.info(f"\n[训练开始] {steps}步, 日志间隔{log_interval}")

        start_time = time.time()
        loss_history = []

        for step in range(steps):
            result = self.train_step(step)
            loss_history.append(result['total_loss'])

            if step % log_interval == 0:
                elapsed = time.time() - start_time
                _log.info(
                    f"[{step:04d}] loss={result['total_loss']:.4f} "
                    f"time={elapsed:.1f}s"
                )

        elapsed = time.time() - start_time
        avg_loss = np.mean(loss_history) if loss_history else 0.0

        _log.info(f"\n[训练完成] 平均损失={avg_loss:.4f}, 用时={elapsed:.1f}s")

        return {
            'avg_loss': avg_loss,
            'total_steps': steps,
            'elapsed': elapsed,
            'loss_history': loss_history
        }


class ConfigOrchestrator:
    """配置驱动的运行时编排器"""

    def __init__(self, call_specs: Dict[str, Any], wiring_rules: List[Dict[str, Any]]):
        self.call_specs = call_specs
        self.wiring_rules = wiring_rules
        self.modules: Dict[str, Any] = {}

        # 按阶段分组调用规范
        self.phase_specs: Dict[str, List[Dict[str, Any]]] = {}
        for phase in ["encode_pre", "forward_core", "cognitive_post", "aux_post", "loss_compute"]:
            self.phase_specs[phase] = []

        self._build_phase_specs()

    def _build_phase_specs(self):
        """按阶段分组调用规范"""
        for module_key, spec_list in self.call_specs.items():
            for spec in spec_list:
                call_site = spec.get('call_site')
                if call_site in self.phase_specs:
                    self.phase_specs[call_site].append({
                        'module_key': module_key,
                        'method': spec.get('call_method'),
                        'args': spec.get('call_args', {}),
                        'kwargs': spec.get('call_kwargs', {}),
                        'priority': spec.get('priority', 50),
                        'output_key': spec.get('output_key')
                    })

        # 按优先级排序
        for phase in self.phase_specs:
            self.phase_specs[phase].sort(key=lambda x: x['priority'])

    def register_modules(self, modules: Dict[str, Any]):
        """注册模块"""
        self.modules.update(modules)

    def execute_phase(self, phase: str, state: Dict[str, Any]):
        """执行指定阶段的所有模块调用"""
        specs = self.phase_specs.get(phase, [])
        
        for spec in specs:
            module_key = spec['module_key']
            module = self.modules.get(module_key)
            
            if module is None:
                continue

            # 解析参数（支持从state中获取）
            args = {}
            for arg_name, state_key in spec['args'].items():
                args[arg_name] = state.get(state_key)
            
            kwargs = {}
            for kw_name, kw_value in spec['kwargs'].items():
                if isinstance(kw_value, dict):
                    kwargs[kw_name] = state.get(list(kw_value.keys())[0]) if kw_value else None
                else:
                    kwargs[kw_name] = kw_value

            # 调用方法
            method_name = spec['method']
            if hasattr(module, method_name):
                try:
                    method = getattr(module, method_name)
                    if args:
                        result = method(**args)
                    elif kwargs:
                        result = method(**kwargs)
                    else:
                        result = method()

                    # 保存输出到state
                    output_key = spec.get('output_key')
                    if output_key:
                        state[output_key] = result

                    # 如果是损失计算阶段，收集损失
                    if phase == 'loss_compute' and isinstance(result, dict):
                        for k, v in result.items():
                            if 'loss' in k.lower() and isinstance(v, torch.Tensor):
                                state['loss'][k] = v

                except Exception as e:
                    _log.debug(f"[{module_key}.{method_name}] 调用失败: {e}")


def main():
    """配置驱动训练入口"""
    _log.info("═" * 70)
    _log.info("  配置驱动训练器 — 让配置文件真正生效")
    _log.info("═" * 70)

    # 初始化训练器
    trainer = ConfigDrivenTrainer()

    # 加载配置
    trainer.load_config()

    # 发现模块
    trainer.discover_modules()
    _log.info(f"\n[模块状态] 已发现 {len(trainer.modules)} 个模块")

    # 构建编排器
    trainer.build_orchestrator()

    # 执行训练
    result = trainer.train(steps=30, log_interval=5)

    # 输出摘要
    print("\n" + "═" * 70)
    print("  训练摘要")
    print("═" * 70)
    print(f"总步数: {result['total_steps']}")
    print(f"平均损失: {result['avg_loss']:.4f}")
    print(f"用时: {result['elapsed']:.1f}秒")
    print(f"调用阶段: {trainer._phase_order}")
    print("═" * 70)


if __name__ == "__main__":
    main()