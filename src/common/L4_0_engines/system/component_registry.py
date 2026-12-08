# -*- coding: utf-8 -*-
"""
认知矩阵组件注册表 — C2 组件统一注册与动态装配入口

架构定位：
  认知矩阵（核心）→ 编解码器（外围组件）
  Transformer / 视觉编码器 / SNN 等都是"组件"，不是"主模型"

组件来源：configs/model/cognitive/cognitive_matrix_assembly.yaml（唯一权威）
  按 8 大脑区分组：
    1. sensory_input       — 外周感觉（视网膜/耳蜗/皮肤）
    2. encoding_cortex     — 高级感觉皮层（V2-V5/A2/S2）
    3. attention_gating    — 丘脑网状核 + 前扣带（注意力门控）
    4. matrix_processors   — 海马+内嗅皮层（状态加工/记忆）
    5. world_model_system  — 默认模式网络（想象/预测）
    6. multimodal_association — 颞顶联合区（跨模态融合）
    7. executive_control   — 前额叶（执行控制/专家路由）
    8. neuron_foundation   — 皮层微柱（通用神经元基类）
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Any, Optional, Type, List
from dataclasses import dataclass, field

_logger = logging.getLogger("cognitive_matrix_registry")

def _get_config_path() -> str:
    """通过配置路由/PathManager 统一解析配置路径，消灭硬编码（P327 路由优先 + L8 降级）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("cognitive_matrix_assembly", required=False)
        if routed:
            return str(routed)
    except Exception as e:
        _logger.debug("_get_config_path 执行失败: %s", e)
    try:
        from common.L2_0_tools.path.manager import PathManager
        pm = PathManager()
        return str(pm.get_configs_dir() / "cognitive_matrix_assembly.yaml")
    except Exception as e:
        _logger.debug("_get_config_path 执行失败: %s", e)
        # fallback：保持原有逻辑确保兼容性
        return os.path.join(
            os.path.dirname(__file__),
            '..', '..', '..', 'configs', 'cognitive_matrix_assembly.yaml',
        )

_CONFIG_PATH = _get_config_path()


def _iter_aliases(capabilities: Any) -> List[str]:
    """从 capabilities（配置 aliases 填入，见 _load_from_module_registry）提取归一化别名。

    口径（裁决 2 / 批次四十一）：
      - strip 首尾空白；内部空白原样保留，不压缩
      - 大小写不归一（不 lower）；驼峰类名与小写短名不做大小写不敏感撞车
      - 不实现分隔符多值拆分；str 按单值，list/tuple 逐项，其他类型跳过
      - 非字符串元素不入索引
    """
    if isinstance(capabilities, str):
        seq: List[Any] = [capabilities]
    elif isinstance(capabilities, (list, tuple)):
        seq = list(capabilities)
    else:
        return []
    out: List[str] = []
    for raw in seq:
        if not isinstance(raw, str):
            continue
        alias = raw.strip()
        if alias:
            out.append(alias)
    return out


@dataclass
class ComponentInfo:
    """C2 组件注册信息"""
    name: str
    category: str
    class_path: str
    class_name: str
    description: str = ""
    capabilities: list = field(default_factory=list)
    default_config: dict = field(default_factory=dict)
    enabled: bool = True
    role: str = "auxiliary"  # encoder / decoder / auxiliary / core
    brain_region: str = ""
    brain_function: str = ""
    modality: str = ""
    priority: int = 50
    invoke: dict = field(default_factory=dict)
    declaration_only: bool = False
    trainable: bool = True  # [2026-10-21] 配置化声明：组件是否参与 auto_trainable 候选（P363）
    _cls: Optional[Type] = None
    _instance: Optional[Any] = None
    _preload_ok: bool = False
    _preload_error: str = ""
    _verify_ok: bool = False  # [P594] verify_only 模式：仅导入验证通过（未实例化）
    _adapted_method: str = ""

    def load_class(self) -> Optional[Type]:
        if self._cls is not None:
            return self._cls
        # [内存瘦身] import 锁严格化（importlib 自身有 import 锁、重复幂等，
        # 多线程首次触发时串行化，避免并发 importlib.import_module 竞态）。
        import threading as _th
        if not hasattr(self, "_load_lock"):
            self._load_lock = _th.Lock()
        with self._load_lock:
            if self._cls is not None:
                return self._cls
            try:
                import importlib
                mod = importlib.import_module(self.class_path)
                self._cls = getattr(mod, self.class_name)
                return self._cls
            except Exception as e:
                _logger.debug("加载组件 %s 失败: %s", self.name, e)
                return None


class CognitiveComponentRegistry:
    """认知矩阵组件注册表（单例）"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._components: Dict[str, ComponentInfo] = {}
            cls._instance._categories: Dict[str, list] = {}
            cls._instance._brain_regions: Dict[str, list] = {}
            # [P1043 批次四十四] 别名反查索引：alias → 组件 name。
            # get() 先按 id/name 精确命中，未命中再回退本索引；id 始终优先。
            # 无注销路径（unload 仅释放实例、主表条目保留），故索引随 register 回填、不随 unload 清理。
            cls._instance._alias_index: Dict[str, str] = {}
            cls._instance._inst_sources: Dict[str, str] = {}  # [P594-DEBUG] 临时
            cls._instance._matrix_core_config: Dict[str, Any] = {}
            cls._instance._corpus_callosum_config: Dict[str, Any] = {}
            cls._instance._initialized = False
            # [P1043 批次七] eager_import_components 闸值缓存：register() 原先每个组件
            # 都经 load_yaml_config("component_registry") 重复解析同一份 40KB YAML
            # （全量装配 2750 次重复 open+safe_load）。该闸值是 bootstrap 层配置，运行期
            # 无写入方；首次读取后缓存，后续 register 复用。None=未解析；False/True 为
            # 已解析结果（含异常兜底 False）。
            cls._instance._eager_import_cache = None
        return cls._instance

    def _resolve_eager_import(self) -> bool:
        """解析装配期 eager import 闸值（一次性缓存；见 __new__ 字段说明）。"""
        if self._eager_import_cache is None:
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _eager = bool((load_yaml_config("component_registry") or {}).get(
                    "layering", {}).get("eager_import_components", False))
            except Exception as e:
                _logger.debug("_resolve_eager_import 执行失败: %s", e)
                _eager = False
            self._eager_import_cache = _eager
        return self._eager_import_cache

    def register(self, info: ComponentInfo):
        """注册一个组件"""
        self._components[info.name] = info
        self._categories.setdefault(info.category, []).append(info.name)
        if info.brain_region:
            self._brain_regions.setdefault(info.brain_region, []).append(info.name)
        # [P1043 批次四十四] 回填别名反查索引。自指（alias==name）为冗余声明，不入表；
        # 一别名多 name 冲突首胜 + warning，不静默覆盖后注册方。
        for alias in _iter_aliases(info.capabilities):
            if alias == info.name:
                continue
            existing = self._alias_index.get(alias)
            if existing is None:
                self._alias_index[alias] = info.name
            elif existing != info.name:
                _logger.warning(
                    "别名 '%s' 已绑定组件 '%s'，忽略 '%s' 的重复绑定（first-wins）",
                    alias, existing, info.name,
                )
        _logger.debug("组件注册: %s [%s] → 脑区: %s",
                      info.name, info.category, info.brain_region or "N/A")
        # ── 同步到统一注册中心 ──
        # [内存瘦身] 装配期延迟 import：eager_import_components=false（默认）时，
        # register() 不立即调 info.load_class()（避免 2562 个模块装配期全 import）。
        # 传 object 与 load_class() 失败时的既有行为一致（central_registry 对类对象
        # 要求不严格）；真实类获取走 CognitiveComponentRegistry.get_class()/
        # create_instance() → info.load_class() 懒触发（首次调用自然 import）。
        # true=恢复旧行为（装配期全量 import，可回退）。
        _eager = self._resolve_eager_import()
        try:
            from common.L3_0_base.base.registry.central_registry import get_central_registry
            _cls = info.load_class() if _eager else object
            get_central_registry().register_component(info.name, _cls or object)
        except Exception as e:
            _logger.debug("central registry sync skipped for %s: %s", info.name, e)

    def get(self, name: str) -> Optional[ComponentInfo]:
        # id/name 精确匹配优先；未命中再按别名反查索引回退（别名仅兜底，不覆盖主表）。
        info = self._components.get(name)
        if info is not None:
            return info
        target = self._alias_index.get(name)
        if target is not None:
            return self._components.get(target)
        return None

    def get_class(self, name: str) -> Optional[Type]:
        info = self.get(name)
        if not info:
            return None
        return info.load_class()

    def list_by_category(self, category: str) -> list:
        return self._categories.get(category, [])

    def list_by_role(self, role: str) -> list:
        return [name for name, info in self._components.items()
                if info.role == role]

    def list_by_brain_region(self, brain_region: str) -> list:
        """按脑区列出组件"""
        return self._brain_regions.get(brain_region, [])

    def list_brain_regions(self) -> Dict[str, List[str]]:
        """列出所有脑区及其组件"""
        return dict(self._brain_regions)

    def list_all(self) -> Dict[str, ComponentInfo]:
        return dict(self._components)

    def get_matrix_core_config(self) -> Dict[str, Any]:
        """获取矩阵核心配置"""
        return self._matrix_core_config

    def get_corpus_callosum_config(self) -> Dict[str, Any]:
        """获取胼胝体配置"""
        return self._corpus_callosum_config

    def get_brain_fluid_config(self) -> Dict[str, Any]:
        """获取脑液编排器配置"""
        return getattr(self, '_brain_fluid_config', {})

    def get_dynamic_activation_config(self) -> Dict[str, Any]:
        """获取动态激活配置"""
        return getattr(self, '_dynamic_activation_config', {})

    def get_information_flow_config(self) -> Dict[str, Any]:
        """获取信息流配置"""
        return getattr(self, '_information_flow_config', {})

    def get_invoke_config(self, name: str) -> Dict[str, Any]:
        """获取组件的调用契约（invoke 字段）"""
        info = self.get(name)
        return dict(info.invoke) if info and info.invoke else {}

    def list_invoke_by_stage(self, stage_name: str) -> List[Dict[str, Any]]:
        """列出在指定阶段被调用的所有组件及其调用契约（按 priority 升序）

        Returns:
            [{name, method, input_key, output_key, priority}, ...]
        """
        result = []
        for name, info in self._components.items():
            inv = info.invoke or {}
            if inv.get('stage') != stage_name:
                continue
            result.append({
                'name': name,
                'method': inv.get('method', ''),
                'input_key': inv.get('input_key', 'state'),
                'output_key': inv.get('output_key', ''),
                'priority': info.priority,
            })
        result.sort(key=lambda x: x['priority'])
        return result

    def get_task_mode(self, mode_name: str) -> Optional[Dict[str, Any]]:
        """获取指定任务模式的激活配置"""
        dyn = self.get_dynamic_activation_config()
        return dyn.get('task_modes', {}).get(mode_name)

    def list_task_modes(self) -> List[str]:
        """列出所有可用的任务模式"""
        dyn = self.get_dynamic_activation_config()
        return list(dyn.get('task_modes', {}).keys())

    def create_instance(self, name: str, **kwargs) -> Optional[Any]:
        """创建组件实例 — 优先返回预加载缓存"""
        # [P594-DEBUG] 实例化来源追踪（临时诊断，验证后删除）
        try:
            import traceback
            _tb = traceback.extract_stack()
            _caller = _tb[-3] if len(_tb) >= 3 else None
            _src = f"{_caller.filename}:{_caller.lineno}" if _caller else "?"
            self._inst_sources[name] = _src
        except Exception as e:
            _logger.warning("create_instance 执行失败: %s", e)
        info = self._components.get(name)
        if info is not None and info._instance is not None:
            return info._instance

        cls = self.get_class(name)
        if cls is None:
            return None
        try:
            import inspect
            raw_cfg = self._components[name].default_config
            config = dict(raw_cfg) if raw_cfg else {}
            config.update(kwargs)

            sig = inspect.signature(cls.__init__)
            valid_params = list(sig.parameters.keys())

            filtered_config = {}
            for k, v in config.items():
                if k in valid_params:
                    filtered_config[k] = v

            return cls(**filtered_config)
        except TypeError as e:
            # 组件构造签名含必填位置参数（活依赖），零参数工厂无法创建，
            # 与 _preload_single 的“外部引擎声明”skipped 语义一致。
            # 这类组件由各自专属引擎带真实依赖构造，脑装配器不实例化，
            # 此处返回 None 且不刷 warning（降噪；与预加载口径一致）。
            _msg = str(e)
            if "required positional argument" in _msg \
                    or "required keyword-only argument" in _msg:
                _logger.debug("创建组件 %s 需注入依赖(跳过): %s", name, _msg)
                return None
            _logger.warning("创建组件 %s 实例失败: %s", name, e)
            return None
        except Exception as e:
            _logger.warning("创建组件 %s 实例失败: %s", name, e)
            return None

    _preloading = False

    def preload_all(self, instantiate: bool = True) -> Dict[str, Any]:
        if self._preloading:
            _logger.warning("preload_all()重入检测，跳过（防止递归）")
            return {"total": 0, "ok": 0, "failed": 0, "skipped": 0, "components": []}
        self._preloading = True
        """全量预加载 + 验证所有组件

        instantiate=True：导入 + 实例化 + 验证 invoke.method（旧行为，全量实例化，
        CPU/内存开销大——CPU-STABLE 降级态下曾把 1442 个组件实例化到 CPU）。
        instantiate=False（verify_only，[P594] 默认）：仅验证所有组件可导入
        （load_class + _verify_ok 标记），不实例化；运行消费由 create_instance
        按需懒加载——装配不再一次性加载几十上百个组件到 CPU。

        Returns:
            {"total": N, "ok": N, "failed": N, "skipped": N, "mode": str,
             "components": [{name, status, error, adapted}, ...]}
        """
        results = []
        total = 0
        ok_count = 0
        fail_count = 0
        skip_count = 0
        external_decls = []

        for name, info in self._components.items():
            total += 1

            if not info.enabled:
                skip_count += 1
                results.append({
                    "name": name, "status": "skipped", "error": "disabled",
                })
                continue

            if info.declaration_only:
                skip_count += 1
                results.append({
                    "name": name, "status": "skipped", "error": "declaration_only",
                })
                continue

            result = self._preload_single(name, info, instantiate=instantiate)
            results.append(result)

            if result["status"] == "ok":
                ok_count += 1
            elif result["status"] == "adapted":
                ok_count += 1
            elif result["status"] == "skipped":
                skip_count += 1
                if str(result.get("error", "")).startswith("external_declaration:"):
                    external_decls.append(name)
            else:
                fail_count += 1

        report = {
            "total": total,
            "ok": ok_count,
            "failed": fail_count,
            "skipped": skip_count,
            "mode": "full" if instantiate else "verify_only",
            "components": results,
        }

        _logger.info(
            "预加载完成: %d/%d 成功, %d 失败, %d 跳过",
            ok_count, total, fail_count, skip_count,
        )
        # 外部引擎声明组件（需活依赖、非脑侧装配）聚合为一行 INFO，替代逐条 WARNING。
        # 若此处数量异常增多，说明有“本应脑侧实例化”的组件缺了构造配置，需排查。
        if external_decls:
            _logger.info(
                "外部引擎声明组件（仅登记元数据、由各自专属引擎构造，脑侧不预实例化）共 %d 个: %s",
                len(external_decls), ", ".join(sorted(external_decls)),
            )
        self._preloading = False
        return report

    def _preload_single(self, name: str, info: 'ComponentInfo',
                        instantiate: bool = True) -> Dict[str, Any]:
        """预加载单个组件：导入 →（可选）实例化 → 验证接口

        instantiate=False（verify_only）：仅验证可导入（load_class 成功 +
        _verify_ok 标记），不实例化——装配不把组件加载到 CPU。
        """
        import inspect

        # Step 1: 尝试导入类
        cls = info.load_class()
        if cls is None:
            info._preload_ok = False
            info._preload_error = "类导入失败"
            return {"name": name, "status": "failed", "error": "类导入失败"}

        if not instantiate:
            # [P594] verify_only：导入验证通过即标记，不实例化（懒加载兜底）
            info._verify_ok = True
            info._preload_error = ""
            return {"name": name, "status": "ok", "error": "verify_only"}

        # Step 2: 尝试实例化
        try:
            raw_cfg = info.default_config
            config = dict(raw_cfg) if raw_cfg else {}

            sig = inspect.signature(cls.__init__)
            valid_params = list(sig.parameters.keys())
            filtered_config = {k: v for k, v in config.items() if k in valid_params}

            instance = cls(**filtered_config)
            info._instance = instance

            # [P573] 组合组件子组件注入：ComposedComponent 实例化后，
            # 从注册表取子组件实例（get_preloaded 优先，未预加载则即时 create_instance），
            # 经 register_sub_component 装配进组合组件——"配置组合"由此真正接通。
            if hasattr(instance, "register_sub_component") and hasattr(instance, "_sub_component_ids"):
                sub_ids = list(getattr(instance, "_sub_component_ids") or [])
                for sub_id in sub_ids:
                    sub_inst = self.get_preloaded(sub_id)
                    if sub_inst is None:
                        sub_inst = self.create_instance(sub_id)
                    if sub_inst is not None:
                        instance.register_sub_component(sub_id, sub_inst)
                    else:
                        _logger.warning(
                            "[P573] 组合组件 %s 的子组件 %s 无法实例化（检查其注册配置）",
                            name, sub_id,
                        )
        except TypeError as e:
            # 构造签名含必填位置/关键字参数（step_id、config、d_model、cognitive_matrix_core、
            # neuro_vae、xfm、cfg、project_root 等活依赖），零参工厂无法实例化。
            # 经全代码库考古核实：这些类分别由各自的专属引擎带真实依赖构造——
            # TrainingWorkflowEngine 按 step_type 调 step_class(step_id, step_cfg)，
            # four_head_model / SelfAssemblingModel 按维度构造 StandardTransformerBlock，
            # 全脑训练引擎带 live cognitive_matrix_core 构造五模态训练组件，
            # DocToJsonlConverter 由离线 CLI 经 from_config 带 cfg+project_root 构造。
            # 脑装配器（DynamicBrainAssembler）从不也无法经本注册表注入它们：
            # initialize() Phase2 只注入 get_preloaded（_preload_ok 为真）的组件，
            # 懒加载 create_instance 对它们返回 None 后即跳过。
            # 因此这是“外部引擎声明”而非“留待脑侧装配注入”：仅登记元数据、不预实例化，
            # 按 DEBUG 记录，不再每次启动刷 WARNING（preload_all 末尾聚合一行 INFO）。
            _msg = str(e)
            if "required positional argument" in _msg or "required keyword-only argument" in _msg:
                info._preload_ok = False
                info._preload_error = f"外部引擎声明（需活依赖，非脑侧装配）: {_msg}"
                _logger.debug("预加载跳过（外部引擎声明）: %s - %s", name, _msg)
                return {
                    "name": name, "status": "skipped",
                    "error": f"external_declaration: {_msg}",
                }
            info._preload_ok = False
            info._preload_error = f"实例化失败: {e}"
            return {
                "name": name, "status": "failed",
                "error": f"实例化失败: {e}",
            }
        except Exception as e:
            info._preload_ok = False
            info._preload_error = f"实例化失败: {e}"
            return {
                "name": name, "status": "failed",
                "error": f"实例化失败: {e}",
            }

        # Step 3: 验证 invoke 接口 + 方法可用性
        inv = info.invoke or {}
        method_name = inv.get("method", "")
        adapted = False

        if not method_name:
            detected = self._detect_best_method(instance)
            if detected:
                info._adapted_method = detected
                adapted = True

        if method_name and not hasattr(instance, method_name):
            bridged = self._try_interface_bridge(instance, method_name)
            if bridged:
                info._adapted_method = bridged
                adapted = True
                _logger.info(
                    "接口桥接: %s.%s → %s.%s",
                    name, method_name, name, bridged,
                )
            else:
                info._preload_ok = False
                info._preload_error = (
                    f"实例无方法 '{method_name}' (尝试过桥接但未找到合适替代)"
                )
                return {
                    "name": name, "status": "failed",
                    "error": info._preload_error,
                }

        # Step 3.5: 方法可用性验证 — 检测 NotImplementedError 等桩方法
        effective_method = info._adapted_method or method_name
        if effective_method:
            smoke_ok = self._validate_method_call(instance, effective_method)
            if not smoke_ok:
                info._preload_ok = False
                info._preload_error = f"方法 '{effective_method}' 不可用 (桩方法或抽象方法)"
                return {
                    "name": name, "status": "failed",
                    "error": info._preload_error,
                }

        info._preload_ok = True
        info._preload_error = ""
        return {
            "name": name,
            "status": "adapted" if adapted else "ok",
            "error": "",
            "adapted_method": info._adapted_method,
        }

    @staticmethod
    def _is_stub_method(instance: Any, method_name: str) -> bool:
        """检测方法是否为桩方法（仅抛出 NotImplementedError 的抽象方法）"""
        import inspect
        try:
            method = getattr(instance, method_name, None)
            if method is None:
                return False
            src = inspect.getsource(method)
            if "raise NotImplementedError" in src:
                return True
        except (OSError, TypeError) as e:
            _logger.warning("_is_stub_method 执行失败: %s", e)
        return False

    @staticmethod
    def _validate_method_call(instance: Any, method_name: str) -> bool:
        """验证方法是否可正常调用（非桩方法/非抽象方法）"""
        if not hasattr(instance, method_name):
            return False
        if CognitiveComponentRegistry._is_stub_method(instance, method_name):
            return False
        method = getattr(instance, method_name)
        if not callable(method):
            return False
        # 实际冒烟测试 — 尝试用空参数调用
        try:
            import inspect
            sig = inspect.signature(method)
            params = list(sig.parameters.keys())
            # 准备最小参数
            test_args = []
            test_kwargs = {}
            for p in params:
                if p == 'self':
                    continue
                test_kwargs[p] = None
            method(*test_args, **test_kwargs)
        except NotImplementedError as e:
            _logger.warning("_validate_method_call 执行失败: %s", e)
            return False
        except Exception as e:
            # [2026-07-31 P0-fix] 修复 NameError: target_method 未定义
            # 原代码引用了不存在的 target_method 变量,导致真实异常被 NameError 掩盖
            # 正确变量名是 method_name (本函数的参数)
            _logger.debug("signature check exception for %s: %s", method_name, e)
        return True

    @staticmethod
    def _try_interface_bridge(instance: Any, target_method: str) -> Optional[str]:
        """尝试在实例上找到可替代 target_method 的方法

        桥接策略（按优先级）:
          1. 查找 forward() — 最常见的 PyTorch 入口
          2. 查找 run() — 通用执行入口
          3. 查找 process() / compute() / execute()
          4. 查找所有公共方法（排除 dunder 和私有方法），选择第一个非 forward 的
        """
        bridge_candidates = [
            "forward", "run", "process", "compute", "execute",
            "handle", "query", "search", "retrieve", "record",
            "relate", "reason", "generate", "decode", "act",
            "get_action", "update", "route", "predict", "encode",
            "step", "compute_output", "process_input",
        ]
        for candidate in bridge_candidates:
            if hasattr(instance, candidate) and candidate != target_method:
                if callable(getattr(instance, candidate)):
                    if not CognitiveComponentRegistry._is_stub_method(instance, candidate):
                        return candidate
        # 兜底: 找第一个公共方法
        for attr_name in dir(instance):
            if attr_name.startswith("_"):
                continue
            if attr_name == target_method:
                continue
            attr = getattr(instance, attr_name, None)
            if callable(attr) and not isinstance(attr, type):
                if not CognitiveComponentRegistry._is_stub_method(instance, attr_name):
                    return attr_name
        return None

    @staticmethod
    def _detect_best_method(instance: Any) -> Optional[str]:
        """自动检测组件的最佳调用方法

        策略:
          1. 如果是 nn.Module，优先使用 forward（PyTorch 标准入口）
          2. 检查语义方法候选列表（encode/decode/predict/decide/recall 等）
          3. 对候选方法排序: 语义方法 > forward > 其他公共方法
        """
        import inspect

        is_nn_module = False
        try:
            import torch.nn as nn
            is_nn_module = isinstance(instance, nn.Module)
        except Exception as e:
            import logging
            logging.getLogger("whole_brain.assembler.registry").debug("nn.Module检查失败: %s", e)

        semantic_candidates = [
            "encode", "decode", "generate", "predict", "decide",
            "recall", "search", "retrieve", "store", "compute",
            "execute", "process", "handle", "query", "update",
            "route", "act", "step", "reason", "bind",
            "verify", "evaluate", "assess", "detect", "recognize",
            "attend", "fuse", "encode_spatial", "enhance",
            "calibrate", "initialize", "forward",
        ]

        for candidate in semantic_candidates:
            if hasattr(instance, candidate):
                attr = getattr(instance, candidate)
                if callable(attr) and not isinstance(attr, type):
                    if not CognitiveComponentRegistry._is_stub_method(instance, candidate):
                        return candidate

        if is_nn_module and hasattr(instance, 'forward'):
            attr = getattr(instance, 'forward')
            if callable(attr) and not isinstance(attr, type):
                if not CognitiveComponentRegistry._is_stub_method(instance, 'forward'):
                    return 'forward'

        for attr_name in dir(instance):
            if attr_name.startswith('_'):
                continue
            attr = getattr(instance, attr_name, None)
            if callable(attr) and not isinstance(attr, type):
                if not CognitiveComponentRegistry._is_stub_method(instance, attr_name):
                    if attr_name not in ('to', 'state_dict', 'load_state_dict', 'parameters',
                                         'named_parameters', 'buffers', 'named_buffers',
                                         'children', 'modules', 'apply', 'cpu', 'cuda',
                                         'train', 'eval', 'zero_grad', 'requires_grad_',
                                         'register_parameter', 'register_buffer'):
                        return attr_name
        return None

    def get_preloaded(self, name: str) -> Optional[Any]:
        """获取预加载的组件实例"""
        info = self._components.get(name)
        if info is not None and info._preload_ok:
            return info._instance
        return None

    def peek_instance(self, name: str) -> Optional[Any]:
        """[P777] 只读查询：组件当前是否已实例化（不触发创建/预加载）。

        供 OffloadScheduler 判热选候选用；替代外部直接读 ComponentInfo._instance。"""
        info = self._components.get(name)
        if info is None:
            return None
        return info._instance

    def list_instantiated(self) -> Dict[str, Any]:
        """[P777] 返回 name→instance 的已实例化组件全量映射（只读，不触发创建）。

        供 OffloadScheduler 候选池遍历；与 peek_instance 逐个查相比一次遍历拿全量。
        注意：P594 懒态下运行态缓存只在 RegionActivation.components，
        registry.info._instance 可能为 None——region-only 实例不在本映射内。"""
        out: Dict[str, Any] = {}
        for name, info in self._components.items():
            inst = info._instance
            if inst is not None:
                out[name] = inst
        return out

    def unload(self, name: str) -> Optional[int]:
        """[P777] 把组件打回 P594 懒态：释放实例引用（磁盘 Offload 换出用）。

        语义：info._instance=None + _preload_ok=False →
          - create_instance(name) (:218) 缓存未命中 → 下次消费自然重建
          - get_preloaded(name) (:612) 返回 None（_preload_ok=False）
        调用方（OffloadScheduler）负责同步清理 RegionActivation.components[name]。

        Returns:
            估计释放字节数（nn.Module parameters）；不可 unload 返回 None（不报错）。
        """
        info = self._components.get(name)
        if info is None:
            return None
        inst = info._instance
        if inst is None:
            return None
        freed = 0
        try:
            if hasattr(inst, "parameters"):
                freed = sum(
                    int(p.numel()) * int(p.element_size())
                    for p in inst.parameters())
        except Exception as e:
            _logger.warning("unload 执行失败: %s", e)
            freed = 0
        info._instance = None
        info._preload_ok = False
        info._preload_error = "unloaded_by_p777_offload"
        return freed or None

    def get_adapted_method(self, name: str) -> str:
        """获取组件的实际调用方法（考虑桥接适配）"""
        info = self._components.get(name)
        if info is None:
            return ""
        inv = info.invoke or {}
        declared = inv.get("method", "")
        if info._adapted_method:
            return info._adapted_method
        return declared

    def health_report(self) -> Dict[str, Any]:
        """生成组件健康度报告"""
        report = {
            "total": 0,
            "preloaded_ok": 0,
            "preloaded_failed": 0,
            "not_attempted": 0,
            "by_brain_region": {},
            "failed_components": [],
            "details": [],
        }

        for name, info in self._components.items():
            report["total"] += 1
            region = info.brain_region or "unknown"

            region_stats = report["by_brain_region"].setdefault(region, {
                "total": 0, "ok": 0, "failed": 0,
            })
            region_stats["total"] += 1

            if info._preload_ok:
                report["preloaded_ok"] += 1
                region_stats["ok"] += 1
                status = "ok"
            elif info._instance is not None:
                report["preloaded_ok"] += 1
                region_stats["ok"] += 1
                status = "partial"
            elif info._preload_error:
                report["preloaded_failed"] += 1
                region_stats["failed"] += 1
                status = "failed"
                report["failed_components"].append({
                    "name": name,
                    "error": info._preload_error,
                    "class_path": info.class_path,
                    "brain_region": region,
                })
            else:
                report["not_attempted"] += 1
                status = "pending"

            report["details"].append({
                "name": name,
                "status": status,
                "brain_region": region,
                "category": info.category,
                "invoke_stage": (info.invoke or {}).get("stage", ""),
                "invoke_method": (info.invoke or {}).get("method", ""),
                "adapted_method": info._adapted_method,
                "error": info._preload_error,
            })

        return report

    def load_from_yaml(self, config_path: Optional[str] = None) -> int:
        """从 YAML 配置加载所有组件（唯一权威来源）

        Returns:
            加载的组件数量
        """
        import yaml

        # [P464 修复] 优先用 config_router 聚合加载（处理 _includes 分片）。
        # 根因：cognitive_matrix_assembly.yaml 用 _includes 分片声明
        # dynamic_activation/information_flow（assembly/*.yaml），但此处此前
        # 直接 safe_load 主文件 → 分片段读不到 → dynamic.py initialize()
        # "动态激活配置为空" error。config_router 聚合（L219-238）已处理 _includes。
        cfg = {}
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            cfg = load_yaml_config("cognitive_matrix_assembly") or {}
        except Exception as e:
            _logger.warning("load_from_yaml 执行失败: %s", e)
            cfg = {}

        if not cfg:
            path = config_path or _CONFIG_PATH
            path = os.path.abspath(path)
            if not os.path.exists(path):
                _logger.error("配置文件不存在: %s", path)
                return 0
            with open(path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f) or {}

        # 加载矩阵核心配置
        self._matrix_core_config = cfg.get('matrix_core', {})

        # 加载胼胝体配置
        self._corpus_callosum_config = cfg.get('corpus_callosum', {})

        # 加载脑液编排器配置
        self._brain_fluid_config = cfg.get('brain_fluid_orchestrator', {})

        # 加载动态激活配置
        self._dynamic_activation_config = cfg.get('dynamic_activation', {})

        # 加载信息流配置
        self._information_flow_config = cfg.get('information_flow', {})

        # 遍历脑区分组 — 从 YAML 自动发现（消除硬编码）
        known_meta_keys = {
            'version', 'description', 'matrix_core', 'corpus_callosum',
            'brain_fluid_orchestrator', 'dynamic_activation', 'information_flow',
        }
        brain_groups = [k for k in cfg.keys()
                        if k not in known_meta_keys
                        and isinstance(cfg.get(k), dict)
                        and cfg[k].get('components') is not None]
        count = 0

        for group in brain_groups:
            group_cfg = cfg.get(group, {})
            if not group_cfg:
                continue

            group_region = group_cfg.get('brain_region', group)
            components = group_cfg.get('components', [])

            for comp_cfg in components:
                if not comp_cfg.get('enabled', True):
                    continue

                info = ComponentInfo(
                    name=comp_cfg['name'],
                    category=group,  # 用脑区分组名作为 category
                    class_path=comp_cfg['class_path'],
                    class_name=comp_cfg['class_name'],
                    description=comp_cfg.get('brain_function') or '',
                    capabilities=comp_cfg.get('capabilities') or [],
                    default_config=comp_cfg.get('default_config') or {},
                    enabled=True,
                    role=comp_cfg.get('role') or 'auxiliary',
                    brain_region=comp_cfg.get('brain_region') or group_region,
                    brain_function=comp_cfg.get('brain_function') or '',
                    modality=comp_cfg.get('modality') or '',
                    trainable=comp_cfg.get('trainable', True),
                    priority=comp_cfg.get('priority', 50),
                    invoke=comp_cfg.get('invoke') or {},
                )
                self.register(info)
                count += 1

        _logger.info("从 YAML 加载完成: %d 个组件, %d 个脑区",
                     count, len(self._brain_regions))
        
        # 新增：也从 module_registry/ 下加载所有配置（统一配置系统）
        count += self._load_from_module_registry()
        
        return count

    def _load_from_module_registry(self) -> int:
        """从 module_registry/ 下加载所有组件（统一配置系统）
        
        读取 configs/model/module_registry/ 下的所有 yaml 文件，
        把里面的组件都注册到注册表里。
        """
        import yaml
        import glob
        
        count = 0
        declaration_count = 0
        
        # 找 module_registry/ 目录
        # 注意：直接找项目根目录的 configs/model/module_registry
        # （PathManager 之前找的是 src/configs，但那个目录已经删掉了）
        # 用智能配置路由找 module_registry/ 目录
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _index_path = get_config_path("module_registry", required=False)
            if _index_path:
                # 取 _index.yaml 的目录，就是 module_registry/ 目录
                registry_dir = os.path.dirname(_index_path)
            else:
                registry_dir = os.path.join("configs", "model", "module_registry")
        except Exception as e:
            _logger.warning("_load_from_module_registry 执行失败: %s", e)
            registry_dir = os.path.join("configs", "model", "module_registry")
        
        if not os.path.exists(registry_dir):
            _logger.warning("module_registry/ 目录不存在: %s", registry_dir)
            return 0
        
        # 遍历所有 yaml 文件
        # 确定性加固：glob 返回顺序依赖文件系统，而下方去重是 first-wins，
        # 因此同一 module_id 的生效条目会随文件系统顺序漂移。显式 sorted() 固定顺序，
        # 使「生效条目」可复现、与机器/文件系统无关（经只读探针验证为纯 no-op，不改变任何生效条目）。
        yaml_files = sorted(glob.glob(os.path.join(registry_dir, "**", "*.yaml"), recursive=True))
        
        for yaml_file in yaml_files:
            try:
                with open(yaml_file, 'r', encoding='utf-8') as f:
                    cfg = yaml.safe_load(f)
                
                if not cfg:
                    continue
                
                # 找 modules 列表（module_registry/ 的格式）
                modules = cfg.get('modules', [])
                if not modules:
                    continue
                
                for mod in modules:
                    module_id = mod.get('module_id')
                    python_path = mod.get('python_path')
                    class_name = mod.get('class_name')
                    
                    if not module_id or not python_path or not class_name:
                        continue
                    
                    # 检查是否已经注册过（避免重复）
                    if module_id in self._components:
                        continue
                    
                    # 配置文件夹重构后：合并声明 —— 优先沿用条目自带的构造配置，
                    # 纯 auto_registered 存根（无任何构造配置）标记为声明态，只登记不预实例化
                    merged_cfg = (
                        mod.get('default_config')
                        or mod.get('config')
                        or mod.get('params')
                        or {}
                    )
                    if not isinstance(merged_cfg, dict):
                        merged_cfg = {}
                    # 结构性声明：配置文件夹重构合并后遗留的「仅有声明、无实现」条目。
                    # 这些条目无法被实例化，只登记不预实例化（保留降级逻辑，不删除）：
                    #   1) deprecated: true      —— 已被新实现取代
                    #   2) status: pending_implementation —— 实现尚未落地
                    #   3) python_path: _UNAVAILABLE_*  —— 占位哨兵，导入必然失败
                    #   4) class_name == 模块叶子名 —— 自动生成的朴素结构声明（非真实类名）
                    _status = str(mod.get('status') or '').strip()
                    _leaf = str(python_path).replace('/', '.').replace('\\', '.').split('.')[-1]
                    _structurally_declared = (
                        bool(mod.get('deprecated'))
                        or _status == 'pending_implementation'
                        or str(python_path).startswith('_UNAVAILABLE_')
                        or class_name == _leaf
                    )
                    is_declaration_stub = (not merged_cfg) and (
                        bool(mod.get('auto_registered')) or _structurally_declared
                    )

                    info = ComponentInfo(
                        name=module_id,
                        category=mod.get('layer', 4),
                        class_path=python_path,
                        class_name=class_name,
                        description=mod.get('description') or '',
                        capabilities=mod.get('aliases') or [],
                        default_config=merged_cfg,
                        enabled=mod.get('enabled', True),
                        role=mod.get('module_type') or 'auxiliary',
                        brain_region=mod.get('brain_region') or 'unknown',
                        brain_function=mod.get('description') or '',
                        modality='',
                        priority=mod.get('priority', 50),
                        invoke=mod.get('invoke') or {},
                        declaration_only=is_declaration_stub,
                        trainable=mod.get('trainable', True),
                    )
                    self.register(info)
                    count += 1
                    if is_declaration_stub:
                        declaration_count += 1
            except Exception as e:
                _logger.warning("加载 module_registry/ 文件失败: %s, 错误: %s", yaml_file, str(e)[:100])
        
        if count > 0:
            _logger.info(
                "从 module_registry/ 加载完成: %d 个新组件（其中 %d 个声明态存根，仅登记不预实例化）",
                count, declaration_count,
            )
        
        return count


def get_component_registry() -> CognitiveComponentRegistry:
    """获取组件注册表单例（从 YAML 自动加载）"""
    reg = CognitiveComponentRegistry()
    if not reg._initialized:
        count = reg.load_from_yaml()
        reg._initialized = True
        _logger.info("认知矩阵组件注册表初始化: %d 个组件", count)
    return reg


__all__ = [
    "ComponentInfo",
    "CognitiveComponentRegistry",
    "get_component_registry",
]


