# -*- coding: utf-8 -*-
"""
统一模块注册表 (UnifiedModuleRegistry)
======================================

全脑模型的单一事实来源 (Single Source of Truth)。

四层合一架构:
  Layer 1: 元数据层 — module_registry.yaml (module_id, python_path, layer, brain_region)
  Layer 2: 别名层   — alias_registry.yaml (9类别名 + 薄壳路径)
  Layer 3: 实例层   — _extension_modules + system属性 + orch属性 (运行时对象)
  Layer 4: 金字塔层 — layers.yaml (pyramid_layer: L0-L6)

设计原则:
  1. 单一来源 — 所有配置从统一注册表加载，废弃 module_name_map.yaml
  2. 统一提取 — 自动收集元数据/别名/实例/层信息
  3. 统一分配 — 所有子系统通过 resolve() 获取模块

用法:
    registry = ModuleRegistry(orchestrator)
    registry.collect_all()
    mod, meta = registry.resolve_with_meta("thalamus")
    stats = registry.stats()
"""

import os
import importlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))),
    "configs"
)


class ConnectorModuleRegistry:
    """统一模块注册表 — 全脑模型模块的唯一查找入口。

    四层合一: 元数据 + 别名 + 实例 + 金字塔层
    """

    def __init__(self, orchestrator: Any = None, config_dir: str = None):
        self._orch = orchestrator
        self._config_dir = config_dir or _CONFIG_DIR

        # Layer 3: 实例索引 — name → module instance
        self._modules: Dict[str, Any] = {}
        # Layer 2: 别名索引 — alias → canonical name
        self._aliases: Dict[str, str] = {}
        # Layer 3+ 运行时元信息 — name → {source, type, is_nn_module, ...}
        self._runtime_meta: Dict[str, Dict[str, Any]] = {}
        # 反向索引 — module id → canonical name (去重用)
        self._id_to_name: Dict[int, str] = {}

        # Layer 1: 元数据索引 — module_id → {python_path, module_type, ...}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        # 名称 → module_id (用于把实例名关联到元数据)
        self._name_to_module_id: Dict[str, str] = {}

        # Layer 4: 金字塔层 — module_id → layer number
        self._pyramid_layers: Dict[str, int] = {}

        # [阶段5 架构-品牌分离] arch_id 双向索引
        # arch_id 是与品牌无关的中性架构层模块 ID,通过 arch_id_mapping 从 module_id 派生
        # module_id → arch_id (品牌→中性)
        self._module_id_to_arch_id: Dict[str, str] = {}
        # arch_id → module_id (中性→品牌,双向兼容)
        self._arch_id_to_module_id: Dict[str, str] = {}
        # arch_id_mapping 规则: 品牌前缀 → 中性前缀
        self._arch_id_mapping: Dict[str, str] = {}

        # 配置加载状态
        self._metadata_loaded = False
        self._aliases_loaded = False
        self._pyramid_loaded = False
        self._instances_collected = False

    # ═══════════════════════════════════════════════════════
    #  收集 — 统一提取
    # ═══════════════════════════════════════════════════════

    def collect_all(self):
        """从所有来源收集模块，建立统一索引。

        执行顺序:
          1. 加载元数据 (module_registry.yaml)
          2. 加载别名 (alias_registry.yaml)
          3. 加载金字塔层 (layers.yaml)
          4. 收集运行时实例 (_extension_modules + system + orch + 嵌套)
          5. 关联: 实例名 ↔ module_id ↔ 元数据 ↔ 金字塔层
        """
        self._modules.clear()
        self._aliases.clear()
        self._runtime_meta.clear()
        self._id_to_name.clear()
        self._metadata.clear()
        self._name_to_module_id.clear()
        self._pyramid_layers.clear()
        # [阶段5] 清理 arch_id 索引
        self._module_id_to_arch_id.clear()
        self._arch_id_to_module_id.clear()
        self._arch_id_mapping.clear()

        # Layer 1: 元数据
        self._load_module_registry()

        # Layer 2: 别名
        self._load_alias_registry()

        # Layer 4: 金字塔层
        self._load_pyramid_layers()

        # Layer 3: 运行时实例
        self._visited_ids = set()
        self._collect_extensions_recursive(self._orch, "orch")

        system_obj = self._get_system_obj()
        if system_obj is not None:
            self._collect_attrs(system_obj, "system_attr", skip_if_exists=True)

        self._collect_attrs(self._orch, "orch_attr", skip_if_exists=True)

        for nested_attr in ("_cognitive_orchestrator", "_perception_orchestrator",
                            "_memory_orchestrator", "_brain_soul",
                            "_call_orchestrator", "self_evol_orch"):
            nested = getattr(self._orch, nested_attr, None)
            if nested is None:
                continue
            self._collect_attrs(nested, f"nested:{nested_attr}", skip_if_exists=True)
            self._collect_extensions_recursive(nested, nested_attr)

        # 内置别名 (补充 alias_registry 未覆盖的运行时概念名)
        self._register_runtime_aliases()

        # 关联实例名 ↔ module_id
        self._link_instances_to_metadata()

        self._instances_collected = True
        logger.info(
            "ModuleRegistry 收集完成: %d 实例, %d 别名, %d 元数据条目",
            len(self._modules), len(self._aliases), len(self._metadata)
        )

    # ── Layer 1: 元数据加载 ──

    def _read_registry_data(self) -> Tuple[Optional[List], Dict]:
        """读取注册表：切片目录优先（glob [0-9]*.yaml），单文件回退（Phase 10-补丁17）。

        返回 (modules, meta)；失败返回 (None, {})。
        meta 的 arch_id_mapping 等字段在切片模式下由 _index.yaml 承载。
        """
        # [P483] 修复：活跃注册表实际在 configs/model/module_registry（此前少了 model 层级，
        # 导致一直误读归档 configs/_archive/20260804_module_registry.yaml，活跃切片新模块全部丢失）
        registry_dir = Path(self._config_dir) / "model" / "module_registry"
        if registry_dir.is_dir():
            modules = []
            for f in sorted(registry_dir.rglob("[0-9]*.yaml")):
                with open(f, 'r', encoding='utf-8') as fh:
                    d = yaml.safe_load(fh) or {}
                modules.extend(d.get("modules", []) or [])
            if not modules:
                logger.warning("module_registry 切片目录为空: %s", registry_dir)
                return None, {}
            idx = registry_dir / "_index.yaml"
            meta = {}
            if idx.exists():
                with open(idx, 'r', encoding='utf-8') as fh:
                    idd = yaml.safe_load(fh) or {}
                meta = idd.get("_meta", {}) or {}
            # [P490] 合并自动生成元数据（auto_generated_components.yaml）：
            # 自动扫描组件只有 file/class（src/... 格式），补入统一注册表，
            # 使 P483 懒加载 resolve 对推理组件（spatial/physical/causal 等）真实生效。
            try:
                _ag_path = os.path.join(self._config_dir, "model", "module_registry",
                                        "auto_generated_components.yaml")
                if os.path.exists(_ag_path):
                    with open(_ag_path, 'r', encoding='utf-8') as _fh:
                        _ag = yaml.safe_load(_fh) or []
                    for _e in _ag:
                        _mid = _e.get("id")
                        _f = (_e.get("file") or "").strip()
                        _cls = _e.get("class") or _e.get("class_name") or ""
                        if not _mid or not _f or not _cls:
                            continue
                        _pp = _f
                        if _f.startswith("src/"):
                            _pp = _f[4:].replace("/", ".").replace("\\", ".")
                            if _pp.endswith(".py"):
                                _pp = _pp[:-3]
                        modules.append({
                            "module_id": _mid,
                            "python_path": _pp,
                            "class_name": _cls,
                            "module_type": _e.get("module_type", "algorithm"),
                            "brain_region": _e.get("brain_region", ""),
                            "layer": None,
                            "aliases": [],
                        })
            except Exception:  # noqa: BLE001 — 自动元数据合并失败不阻断注册表加载
                logger.debug("[P490] auto_generated 元数据合并失败，跳过")
            return modules, meta
        path = os.path.join(self._config_dir, "_archive", "20260804_module_registry.yaml")
        if not os.path.exists(path):
            logger.warning("module_registry 单文件快照不存在（归档）: %s", path)
            return None, {}
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return data.get("modules", []), data.get("_meta", {}) or {}

    def _load_module_registry(self):
        """加载 module_registry 元数据（切片目录优先，单文件回退，Phase 10-补丁17）。"""
        modules, meta = self._read_registry_data()
        if modules is None:
            return

        try:
            # [阶段5 架构-品牌分离] 加载 arch_id_mapping 规则
            mapping = meta.get("arch_id_mapping", {}) or {}
            if isinstance(mapping, dict):
                self._arch_id_mapping = {str(k): str(v) for k, v in mapping.items()}
                logger.info("加载 arch_id_mapping: %d 条品牌→中性映射", len(self._arch_id_mapping))

            deprecated_count = 0
            for mod in modules:
                mid = mod.get("module_id")
                if not mid:
                    continue
                # [P0-E] 跳过已标记废弃的模块(路径无效且无法修复)
                if mod.get("deprecated"):
                    deprecated_count += 1
                    continue
                # [阶段5] 从 module_id 派生 arch_id (中性架构层 ID)
                arch_id = self._compute_arch_id(mid)
                self._metadata[mid] = {
                    "module_id": mid,
                    "python_path": mod.get("python_path", ""),
                    "module_type": mod.get("module_type", ""),
                    "description": mod.get("description", ""),
                    "brain_region": mod.get("brain_region", ""),
                    "class_name": mod.get("class_name", ""),
                    "layer": mod.get("layer"),
                    "aliases": mod.get("aliases", []),
                    "parent_id": mod.get("parent_id"),
                    "arch_id": arch_id,
                }

                # 建立双向索引 (仅在 arch_id 与 module_id 不同时,避免自映射覆盖)
                if arch_id and arch_id != mid:
                    self._module_id_to_arch_id[mid] = arch_id
                    # 若多个品牌 module_id 映射到同一 arch_id,保留首个并记录冲突
                    if arch_id not in self._arch_id_to_module_id:
                        self._arch_id_to_module_id[arch_id] = mid
                    else:
                        logger.debug(
                            "arch_id 冲突: %s 已绑定 %s,跳过 %s",
                            arch_id, self._arch_id_to_module_id[arch_id], mid,
                        )
                # arch_id == mid (无品牌前缀的模块) 也加入索引保证可查
                elif arch_id:
                    self._module_id_to_arch_id[mid] = arch_id
                    self._arch_id_to_module_id.setdefault(arch_id, mid)

                # 用 class_name 建立快速映射
                cls_name = mod.get("class_name", "")
                if cls_name:
                    self._name_to_module_id[cls_name.lower()] = mid

                # 把 aliases 也映射过去
                for alias in mod.get("aliases", []):
                    if isinstance(alias, str) and alias:
                        self._name_to_module_id[alias.lower()] = mid

            self._metadata_loaded = True
            logger.info(
                "加载 module_registry.yaml: %d 个模块, %d 个 arch_id 映射, %d 个废弃跳过",
                len(self._metadata), len(self._arch_id_to_module_id), deprecated_count,
            )
        except Exception as e:
            logger.error("加载 module_registry.yaml 失败: %s", e)

    def _compute_arch_id(self, module_id: str) -> str:
        """根据 arch_id_mapping 规则从 module_id 派生中性 arch_id。

        规则: 若 module_id 以 `品牌前缀.` 开头(精确段匹配),则替换为对应中性前缀;
              否则原样返回(无品牌前缀的模块 arch_id == module_id)。

        Args:
            module_id: 品牌层模块 ID,如 "tiandao.L5_0_core"

        Returns:
            中性架构层 ID,如 "whole_brain_system.L5_0_core"
        """
        if not module_id or not self._arch_id_mapping:
            return module_id or ""
        for brand_prefix, arch_prefix in self._arch_id_mapping.items():
            # 精确段匹配: "tiandao.xxx" 或 "tiandao" 自身
            if module_id == brand_prefix:
                return arch_prefix
            if module_id.startswith(brand_prefix + "."):
                return arch_prefix + module_id[len(brand_prefix):]
        return module_id

    # ── Layer 2: 别名加载 ──

    def _load_alias_registry(self):
        """加载 alias_registry.yaml 别名映射。

        重点加载:
          ① pipeline_module_alias — 管道模块别名
          ③ component_name_map — TiandaoSystem 属性命名不一致映射
        """
        path = os.path.join(self._config_dir, "registries", "alias_registry.yaml")
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为默认路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("alias_registry", required=False)
            if _routed:
                path = _routed
        except Exception as e:
            logger.debug("_load_alias_registry 操作失败: %s", e)
        if not os.path.exists(path):
            logger.warning("alias_registry.yaml 不存在: %s", path)
            return

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)

            # ① 管道模块别名
            pipe_aliases = data.get("pipeline_module_alias", {})
            for alias, real_name in pipe_aliases.items():
                if isinstance(real_name, str) and real_name:
                    self._aliases[alias] = real_name

            # ③ TiandaoSystem 属性命名不一致映射
            comp_map = data.get("component_name_map", {})
            for alias, real_name in comp_map.items():
                if isinstance(real_name, str) and real_name:
                    self._aliases[alias] = real_name

            self._aliases_loaded = True
            logger.info("加载 alias_registry.yaml: %d 条管道别名 + %d 条组件映射",
                        len(pipe_aliases), len(comp_map))
        except Exception as e:
            logger.error("加载 alias_registry.yaml 失败: %s", e)

    def _register_runtime_aliases(self):
        """注册运行时概念名的别名（补充 alias_registry 未覆盖的）。

        这些是 call_specs.yaml 中的概念名 → 实际注册名的映射。
        只在 canonical name 存在于注册表时才创建别名。
        """
        runtime_aliases = {
            # 认知矩阵相关（实际注册名为 dual_cognitive）
            "cognitive_matrix": "dual_cognitive",
            "cognitive_system": "dual_cognitive",
            "feedback_learning_system": "dual_cognitive",
            "self_organizing": "dual_cognitive",
            # 深度 Transformer
            "deep_transformer": "deep_transformer",
            # 意识桥接相关（实际注册名为 H）
            "consciousness_bridge_hilbert": "H",
            "hilbert_space": "H",
            "consciousness_bridge_vision": "H",
            "consciousness_bridge_audio": "H",
            "consciousness_bridge_touch": "H",
            "consciousness_bridge_modulation": "H",
            # 世界模型相关
            "world_model_factory": "world_model_factory",
            "dream_time_model": "world_model",
            # 知识图谱相关
            "concept_projector": "concept_graph",
            "knowledge_graph": "concept_graph",
            # 自组装模型
            "self_assembling_model": "model",
            # 脑脊液
            "brain_fluid": "brain_fluid_orchestrator",
            # SNN 相关
            "snn_processor": "spiking_rnn",
            "stdp_learning": "sleep_consolidation",
            # 反射/反省
            "reflection_engine": "reflection_signature",
            # MoE
            "cognitive_moe_router": "moe",
            # 视觉
            "generative_vision": "vision_model",
            # Agent 相关
            "godel_agent": "godel",
            "field_energy": "field_analyzer",
            # 工作记忆 → 独立模块（复合对象: WorkingMemoryBuffer + GABA + DualHilbertMemory）
            "working_memory": "working_memory",
            "dual_memory": "working_memory",
        }
        for alias, canonical in runtime_aliases.items():
            if canonical in self._modules and alias not in self._modules:
                if alias not in self._aliases:
                    self._aliases[alias] = canonical

    # ── Layer 4: 金字塔层加载 ──

    def _load_pyramid_layers(self):
        """加载 layers.yaml 金字塔层定义。"""
        path = os.path.join(self._config_dir, "layers", "layers.yaml")
        if not os.path.exists(path):
            logger.warning("layers.yaml 不存在: %s", path)
            return

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)

            layers_config = data.get("layers_config", {}).get("structure", {})
            for layer_key, layer_info in layers_config.items():
                layer_order = layer_info.get("order")
                if layer_order is not None:
                    self._pyramid_layers[layer_key] = layer_order

            self._pyramid_loaded = True
            logger.info("加载 layers.yaml: %d 层金字塔结构", len(self._pyramid_layers))
        except Exception as e:
            logger.error("加载 layers.yaml 失败: %s", e)

    # ── 关联: 实例 ↔ 元数据 ──

    def _link_instances_to_metadata(self):
        """把运行时实例名与 module_registry 元数据关联。

        匹配策略（优先级从高到低）:
          1. 实例名 == class_name (小写)
          2. 实例名 == module_id 的最后一段
          3. 实例名出现在 module.aliases 中
        """
        if not self._metadata_loaded:
            return

        linked = 0
        for name in self._modules:
            name_lower = name.lower()

            # 策略1: class_name 匹配
            mid = self._name_to_module_id.get(name_lower)
            if mid and mid in self._metadata:
                self._runtime_meta[name]["module_id"] = mid
                self._runtime_meta[name]["pyramid_layer"] = self._metadata[mid].get("layer")
                self._runtime_meta[name]["brain_region"] = self._metadata[mid].get("brain_region")
                self._runtime_meta[name]["python_path"] = self._metadata[mid].get("python_path")
                linked += 1
                continue

            # 策略2: module_id 最后一段匹配
            for mid, mdata in self._metadata.items():
                last_segment = mid.split(".")[-1].lower()
                if last_segment == name_lower:
                    self._runtime_meta[name]["module_id"] = mid
                    self._runtime_meta[name]["pyramid_layer"] = mdata.get("layer")
                    self._runtime_meta[name]["brain_region"] = mdata.get("brain_region")
                    self._runtime_meta[name]["python_path"] = mdata.get("python_path")
                    linked += 1
                    break

        logger.info("实例-元数据关联: %d / %d", linked, len(self._modules))

    # ── 实例注册 ──

    def _register(self, name: str, module: Any, source: str = "",
                  skip_if_exists: bool = False):
        """注册一个模块实例到索引。"""
        mod_id = id(module)

        if mod_id in self._id_to_name:
            existing_name = self._id_to_name[mod_id]
            if name != existing_name:
                if name not in self._aliases:
                    self._aliases[name] = existing_name
            return

        if skip_if_exists and name in self._modules:
            return

        self._modules[name] = module
        self._id_to_name[mod_id] = name

        is_nn = isinstance(module, nn.Module)
        n_params = 0
        n_trainable = 0
        if is_nn:
            n_params = sum(p.numel() for p in module.parameters())
            n_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)

        self._runtime_meta[name] = {
            "source": source,
            "type": type(module).__name__,
            "is_nn_module": is_nn,
            "n_params": n_params,
            "n_trainable": n_trainable,
            "module_id": None,
            "pyramid_layer": None,
            "brain_region": None,
            "python_path": None,
        }

    # ═══════════════════════════════════════════════════════
    #  查找 — 统一分配
    # ═══════════════════════════════════════════════════════

    def resolve(self, name: str) -> Optional[Any]:
        """通过名称或别名解析模块实例。"""
        if name is None:
            return None
        if name in self._modules:
            return self._modules[name]
        if name in self._aliases:
            canonical = self._aliases[name]
            mod = self._modules.get(canonical)
            if mod is not None:
                return mod
        if self._orch is not None:
            mod = getattr(self._orch, name, None)
            if mod is not None and not isinstance(mod, (str, int, float, bool, dict, list, tuple)):
                import types
                if not isinstance(mod, (types.MethodType, types.FunctionType, types.BuiltinFunctionType)):
                    self._register(name, mod, source="orch_attr_fallback")
                    return mod
        # [P483] 元数据兜底实例化 — 注册了 python_path/class 但未装配运行时实例的组件，懒加载激活
        inst = self._instantiate_from_metadata(name)
        if inst is not None:
            return inst
        return None

    def _instantiate_from_metadata(self, name: str) -> Optional[Any]:
        """[P483] 元数据兜底实例化。

        修复"注册了但没工作"：组件在 module_registry 元数据声明了 python_path + class，
        但系统装配时未实例化挂到 orch/system，导致 resolve() 查不到、动态激活失败。
        此处从元数据懒加载实例化（仅无参构造），使有真实实现的组件真正激活。
        import / 实例化 / 构造失败一律返回 None，不抛异常、不影响既有解析路径。
        """
        if name not in self._metadata:
            return None
        mdata = self._metadata[name]
        pp = mdata.get("python_path") or ""
        cls = mdata.get("class") or mdata.get("class_name") or ""
        if not cls:
            return None
        # [P490] file 字段兼容：自动生成元数据只有 file（src/common/.../xxx.py），
        # 转为 python 模块路径（common.xxx.yyy）后照常懒加载实例化，
        # 使 auto_discovered/active 推理组件（spatial/physical/causal 等）真实激活。
        if not pp:
            _file = (mdata.get("file") or "").strip()
            if _file.startswith("src/"):
                pp = _file[4:].replace("/", ".").replace("\\", ".")
                if pp.endswith(".py"):
                    pp = pp[:-3]
        if not pp:
            return None
        try:
            mod = importlib.import_module(pp)
            klass = getattr(mod, cls)
            inst = klass()
        except Exception as e:  # noqa: BLE001 — 兜底不应影响主链路
            logger.debug("[P483] 元数据懒加载实例化失败 %s: %s", name, e)
            return None
        # 纳入统一索引，后续 resolve 直接命中
        self._modules[name] = inst
        self._runtime_meta[name] = {
            "module_id": name,
            "python_path": pp,
            "source": "metadata_lazy",
            "is_nn_module": isinstance(inst, nn.Module),
        }
        logger.info("[P483] 元数据懒加载实例化成功: %s (%s.%s)", name, pp, cls)
        return inst

    def resolve_with_meta(self, name: str) -> Tuple[Optional[Any], Optional[Dict]]:
        """解析模块并返回完整元信息（运行时+配置层）。"""
        mod = self.resolve(name)
        if mod is None:
            return None, None

        mod_id = id(mod)
        canonical = self._id_to_name.get(mod_id, name)
        meta = self._runtime_meta.get(canonical, {}).copy()

        # 补充元数据层信息
        mid = meta.get("module_id")
        if mid and mid in self._metadata:
            cfg_meta = self._metadata[mid]
            meta["description"] = cfg_meta.get("description", "")
            meta["module_type"] = cfg_meta.get("module_type", "")

        return mod, meta

    def get_meta(self, name: str) -> Optional[Dict]:
        """获取模块元信息。"""
        _, meta = self.resolve_with_meta(name)
        return meta

    def get_module_by_id(self, module_id: str) -> Optional[Dict]:
        """通过 module_id 获取元数据（不保证有运行时实例）。"""
        return self._metadata.get(module_id)

    # ── [阶段5] arch_id 双向兼容查询 ──

    def get_arch_id(self, module_id: str) -> Optional[str]:
        """根据 module_id 查询对应的中性 arch_id。

        Args:
            module_id: 品牌层模块 ID,如 "tiandao.L5_0_core"

        Returns:
            中性架构层 ID,如 "whole_brain_system.L5_0_core";未注册返回 None
        """
        return self._module_id_to_arch_id.get(module_id)

    def get_module_id_by_arch(self, arch_id: str) -> Optional[str]:
        """根据中性 arch_id 反查品牌 module_id (双向兼容)。

        用于: 切换品牌后,旧代码用中性名查询,可定位到当前品牌的具体 module_id。

        Args:
            arch_id: 中性架构层 ID,如 "whole_brain_system.L5_0_core"

        Returns:
            当前品牌的 module_id,如 "tiandao.L5_0_core";未注册返回 None
        """
        return self._arch_id_to_module_id.get(arch_id)

    def resolve_by_arch(self, arch_id: str) -> Optional[Any]:
        """通过中性 arch_id 解析模块实例。

        流程: arch_id → module_id → 元数据 → 运行时实例名 → 实例

        Args:
            arch_id: 中性架构层 ID

        Returns:
            模块实例;未找到返回 None
        """
        if not arch_id:
            return None
        # 1. arch_id → module_id
        module_id = self._arch_id_to_module_id.get(arch_id)
        if module_id is None:
            return None
        # 2. module_id → 元数据
        meta = self._metadata.get(module_id)
        if not meta:
            return None
        # 3. 元数据 → 实例名 (优先 class_name,其次 module_id 末段)
        cls_name = meta.get("class_name", "")
        if cls_name and cls_name in self._modules:
            return self._modules[cls_name]
        last_seg = module_id.split(".")[-1]
        if last_seg in self._modules:
            return self._modules[last_seg]
        # 4. 兜底: 走 resolve,允许别名命中
        return self.resolve(cls_name) or self.resolve(last_seg)

    def list_arch_ids(self) -> List[str]:
        """列出所有中性 arch_id。"""
        return sorted(self._arch_id_to_module_id.keys())

    def arch_stats(self) -> Dict[str, Any]:
        """返回 arch_id 映射统计。"""
        brand_count = sum(1 for mid, aid in self._module_id_to_arch_id.items() if mid != aid)
        return {
            "total_modules": len(self._metadata),
            "total_arch_ids": len(self._arch_id_to_module_id),
            "brand_mapped": brand_count,  # 有品牌前缀的模块数
            "neutral_passthrough": len(self._module_id_to_arch_id) - brand_count,  # 无品牌前缀
            "mapping_rules": len(self._arch_id_mapping),
        }

    def list_all(self) -> List[str]:
        """列出所有名称（实例名 + 别名）。"""
        return sorted(list(self._modules.keys()) + list(self._aliases.keys()))

    def list_canonical(self) -> List[str]:
        """列出所有规范实例名。"""
        return sorted(self._modules.keys())

    def list_metadata(self) -> List[str]:
        """列出所有 module_id。"""
        return sorted(self._metadata.keys())

    def contains(self, name: str) -> bool:
        """检查名称是否存在（实例或别名）。"""
        return name in self._modules or name in self._aliases

    def contains_metadata(self, module_id: str) -> bool:
        """检查 module_id 是否在元数据中。"""
        return module_id in self._metadata

    def register_alias(self, alias: str, canonical_name: str):
        """手动注册别名。"""
        if canonical_name in self._modules:
            self._aliases[alias] = canonical_name

    # ═══════════════════════════════════════════════════════
    #  金字塔层查询
    # ═══════════════════════════════════════════════════════

    def get_pyramid_layer(self, name: str) -> Optional[int]:
        """获取模块的金字塔层 (L0-L6)。"""
        meta = self.get_meta(name)
        if meta:
            return meta.get("pyramid_layer")
        return None

    def list_by_layer(self, layer: int) -> List[str]:
        """列出指定金字塔层的所有模块。"""
        result = []
        for name, meta in self._runtime_meta.items():
            if meta.get("pyramid_layer") == layer:
                result.append(name)
        return sorted(result)

    def pyramid_stats(self) -> Dict[int, int]:
        """按金字塔层统计模块数。"""
        counts: Dict[int, int] = {}
        for meta in self._runtime_meta.values():
            layer = meta.get("pyramid_layer")
            if layer is not None:
                counts[layer] = counts.get(layer, 0) + 1
        return dict(sorted(counts.items()))

    # ═══════════════════════════════════════════════════════
    #  统计与诊断
    # ═══════════════════════════════════════════════════════

    def stats(self) -> Dict[str, Any]:
        """返回注册表统计信息。"""
        nn_count = sum(1 for m in self._runtime_meta.values() if m.get("is_nn_module"))
        total_params = sum(m.get("n_params", 0) for m in self._runtime_meta.values())
        total_trainable = sum(m.get("n_trainable", 0) for m in self._runtime_meta.values())

        source_counts: Dict[str, int] = {}
        for m in self._runtime_meta.values():
            src = m.get("source", "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1

        linked_count = sum(
            1 for m in self._runtime_meta.values()
            if m.get("module_id") is not None
        )

        return {
            "total_instances": len(self._modules),
            "total_aliases": len(self._aliases),
            "total_metadata": len(self._metadata),
            "total_names": len(self._modules) + len(self._aliases),
            "nn_modules": nn_count,
            "total_params": total_params,
            "total_trainable": total_trainable,
            "linked_to_metadata": linked_count,
            "link_rate": linked_count / max(len(self._modules), 1),
            "by_source": source_counts,
            "by_pyramid_layer": self.pyramid_stats(),
            "metadata_loaded": self._metadata_loaded,
            "aliases_loaded": self._aliases_loaded,
            "pyramid_loaded": self._pyramid_loaded,
            # [阶段5] arch_id 双向兼容统计
            "arch_id_stats": self.arch_stats(),
        }

    def check_coverage(self, required_names: List[str]) -> Dict[str, Any]:
        """检查给定名称列表的覆盖率。"""
        found = []
        missing = []
        for name in required_names:
            if self.contains(name):
                found.append(name)
            else:
                missing.append(name)
        return {
            "total_required": len(required_names),
            "found": len(found),
            "missing": len(missing),
            "missing_names": missing,
            "coverage_rate": len(found) / max(len(required_names), 1),
        }

    # ═══════════════════════════════════════════════════════
    #  内部工具
    # ═══════════════════════════════════════════════════════

    def _collect_extensions_recursive(self, obj: Any, source_prefix: str = ""):
        """递归收集 obj 及其子对象的 _extension_modules 字典。"""
        if obj is None:
            return
        obj_id = id(obj)
        if obj_id in self._visited_ids:
            return
        self._visited_ids.add(obj_id)

        ext = getattr(obj, "_extension_modules", None)
        if isinstance(ext, dict):
            for key, mod in ext.items():
                if mod is not None:
                    src = f"{source_prefix}:ext" if source_prefix else "extension_modules"
                    self._register(key, mod, source=src)

        for attr in ("self_evol_orch", "system", "_system", "tiandao_system",
                     "_orchestrator", "orch", "_brain_soul",
                     "_cognitive_orchestrator", "_perception_orchestrator"):
            try:
                sub = getattr(obj, attr, None)
            except Exception:
                continue
            if sub is not None and sub is not obj:
                self._collect_extensions_recursive(sub, attr)

    def _collect_attrs(self, obj: Any, source: str = "", skip_if_exists: bool = False):
        """收集对象的可收集属性。"""
        if obj is None:
            return
        for attr_name in dir(obj):
            if attr_name.startswith("_"):
                continue
            try:
                mod = getattr(obj, attr_name)
            except Exception:
                continue
            if mod is None:
                continue
            if self._is_collectible(mod):
                self._register(attr_name, mod, source=source,
                               skip_if_exists=skip_if_exists)

    def _get_system_obj(self) -> Optional[Any]:
        """获取 system 对象。"""
        if self._orch is None:
            return None
        for attr in ("system", "_system", "tiandao_system", "_tiandao_system"):
            candidate = getattr(self._orch, attr, None)
            if candidate is not None:
                return candidate
        return None

    def _is_collectible(self, obj: Any) -> bool:
        """判断对象是否值得收集到注册表。"""
        if isinstance(obj, nn.Module):
            return True
        if callable(obj) and not isinstance(obj, (str, int, float, bool, dict, list, tuple)):
            import types
            if isinstance(obj, (types.MethodType, types.FunctionType, types.BuiltinFunctionType)):
                return False
            return True
        return False

    def refresh(self):
        """重新收集所有模块。"""
        self.collect_all()


# [阶段5 修复] 兼容别名 — runtime_orchestrator.py 等历史代码导入 ModuleRegistry,
# 实际类名为 ConnectorModuleRegistry,添加别名保持兼容
ModuleRegistry = ConnectorModuleRegistry
