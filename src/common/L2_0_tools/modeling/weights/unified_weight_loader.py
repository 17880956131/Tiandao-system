# -*- coding: utf-8 -*-
"""
P312: 统一权重加载协调器
整合WeightAutoLoader、WeightMappingLoader、LanguageModelTree、ParameterDiffusionEngine
提供统一的权重加载、映射、世代循环、参数扩散接口
"""
import hashlib
import os
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _default_mapping_config() -> str:
    # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
    # 路由不可用时降级为默认路径（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("qwen_standard_mapping", required=False)
        if _routed:
            return _routed
    except Exception as e:
        logger.warning("_default_mapping_config 操作失败: %s", e)
    try:
        from common.L1_0_definitions.constants import PROJECT_ROOT
        return str(Path(PROJECT_ROOT) / "configs" / "common" / "weight_migration"
                   / "qwen_standard_mapping.yaml")
    except Exception:  # noqa: BLE001
        return os.path.join("configs", "common", "weight_migration",
                            "qwen_standard_mapping.yaml")


def _default_language_tree_config() -> str:
    # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
    # 路由不可用时降级为默认路径（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("language_model_tree", required=False)
        if _routed:
            return _routed
    except Exception as e:
        logger.warning("_default_language_tree_config 操作失败: %s", e)
    try:
        from common.L1_0_definitions.constants import PROJECT_ROOT
        return str(Path(PROJECT_ROOT) / "configs" / "model" / "language_model_tree.yaml")
    except Exception:  # noqa: BLE001
        return os.path.join("configs", "model", "language_model_tree.yaml")


class UnifiedWeightLoader:
    """统一权重加载协调器

    职责：
    1. 扫描所有可用权重（checkpoint + 第三方模型）
    2. 选择最佳匹配权重
    3. 格式检测与加载（GGUF/safetensors/PyTorch）
    4. 参数名映射与维度投影
    5. 语言模型树世代循环
    6. 参数扩散到全脑
    7. 权重清洗（预留接口）

    设计原则：
    - 单一入口，避免多个加载器各自为政
    - 配置驱动，不硬编码路径
    - 与量化压缩、权重热切换机制联动
    """

    def __init__(
        self,
        checkpoint_root: str = path_canon.canonicalize("data/checkpoints"),
        third_party_root: str = path_canon.canonicalize("data/models"),
        mapping_config: Optional[str] = None,
        language_tree_config: Optional[str] = None,
        device: str = "cpu",
        enable_cleansing: bool = False,
    ):
        self.checkpoint_root = Path(checkpoint_root)
        self.third_party_root = Path(third_party_root)
        self.mapping_config = mapping_config or _default_mapping_config()
        self.language_tree_config = language_tree_config or _default_language_tree_config()
        self.device = device
        self.enable_cleansing = enable_cleansing

        # 子组件（延迟初始化）
        self._auto_loader = None
        self._mapping_loader = None
        self._language_tree = None
        self._diffusion_engine = None
        self._sanitizer = None

        # 状态
        self._initialized = False
        self._current_generation = None
        self._load_history = []

    def initialize(self, language_model: Optional[nn.Module] = None) -> Dict[str, Any]:
        """初始化所有子组件

        Args:
            language_model: 语言模型实例（用于参数扩散）

        Returns:
            初始化报告
        """
        report = {
            "auto_loader": False,
            "mapping_loader": False,
            "language_tree": False,
            "diffusion_engine": False,
            "sanitizer": False,
        }

        # 1. WeightAutoLoader
        try:
            from common.L2_0_tools.modeling.weights.weight_auto_loader import get_weight_auto_loader
            self._auto_loader = get_weight_auto_loader(
                str(self.checkpoint_root), str(self.third_party_root)
            )
            report["auto_loader"] = True
        except Exception as e:
            logger.warning("WeightAutoLoader初始化失败: %s", e)

        # 2. WeightMappingLoader
        try:
            from common.L2_0_tools.modeling.weights.weight_mapping_loader import WeightMappingLoader
            target_dim = 1024
            if language_model is not None and hasattr(language_model, 'embedding'):
                target_dim = language_model.embedding.weight.shape[1]
            if os.path.exists(self.mapping_config):
                self._mapping_loader = WeightMappingLoader(self.mapping_config, target_dim=target_dim)
                report["mapping_loader"] = True
        except Exception as e:
            logger.warning("WeightMappingLoader初始化失败: %s", e)

        # 3. LanguageModelTree
        try:
            from common.L4_0_engines.language.language_model_tree import LanguageModelTree
            if os.path.exists(self.language_tree_config):
                self._language_tree = LanguageModelTree(config_path=self.language_tree_config)
            else:
                self._language_tree = LanguageModelTree()
            report["language_tree"] = True
        except Exception as e:
            logger.warning("LanguageModelTree初始化失败: %s", e)

        # 4. ParameterDiffusionEngine
        try:
            from common.L4_0_engines.training.parameter_diffusion_engine import ParameterDiffusionEngine
            source_dim = 1024
            if language_model is not None and hasattr(language_model, 'embedding'):
                source_dim = language_model.embedding.weight.shape[1]
            self._diffusion_engine = ParameterDiffusionEngine(
                source_dim=source_dim,
                target_dims={
                    "cognitive_matrix": 128,
                    "multimodal_alignment": source_dim,
                    "world_model": source_dim,
                    "visual_cortex": 128,
                    "auditory_cortex": 128,
                },
                diffusion_strength=0.1,
                diffusion_interval=100,
            )
            report["diffusion_engine"] = True
        except Exception as e:
            logger.warning("ParameterDiffusionEngine初始化失败: %s", e)

        # 5. 权重清洗器（可选）
        if self.enable_cleansing:
            try:
                from common.L2_0_tools.sanitizer.base import L2DataSanitizer
                self._sanitizer = L2DataSanitizer()
                report["sanitizer"] = True
            except Exception as e:
                logger.warning("L2DataSanitizer初始化失败: %s", e)

        self._initialized = True
        logger.info("UnifiedWeightLoader初始化完成: %s", report)
        return report

    def scan_all_weights(self) -> List[Dict[str, Any]]:
        """扫描所有可用权重（checkpoint + 第三方模型）

        Returns:
            权重信息列表
        """
        if self._auto_loader is None:
            logger.warning("AutoLoader未初始化")
            return []

        results = self._auto_loader.scan_checkpoints()
        logger.info("扫描到 %d 个权重文件", len(results))
        return results

    def load_language_weights(
        self,
        language_model: nn.Module,
        prefer_third_party: bool = True,
        loss_dict: Optional[Dict[str, float]] = None,
        gradient_dict: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """加载语言模型权重（统一入口）

        Args:
            language_model: 语言模型
            prefer_third_party: 是否优先使用第三方模型权重
            loss_dict: [P445 S2] 各第三方模型名 → loss（由训练/评估循环喂入）。
                非空且树的 orchestration_enabled=true 时，先跑认知统筹，把最低
                loss（dominant）世代排到加载候选最前，实现"按损失统筹选生效版本"。
                缺省 None → 完全走原顺序（第一个 ready 即生效），零回归。
            gradient_dict: [P445 S2] 各模型名 → 梯度（与 loss_dict 配对喂入）。

        Returns:
            加载报告
        """
        if not self._initialized:
            self.initialize(language_model)

        report = {
            "source": None,
            "status": "not_loaded",
            "matched_params": 0,
            "skipped_params": 0,
        }

        # 1. 优先使用第三方模型权重（通过模型树配置）
        if prefer_third_party and self._language_tree is not None:
            # 从模型树里获取所有语言模型
            language_models = self._language_tree.get_language_models()
            logger.info("从模型树获取到 %d 个语言模型", len(language_models))

            # [P445 S2] 认知统筹选代：调用方喂入各模型 loss_dict 且树开关开启时，
            # 先跑 cognitive_orchestration（其内部已把 dominant 世代落地到树状态），
            # 再把最低 loss（dominant）世代的节点稳定排到候选最前 → 真正"按损失
            # 统筹选生效版本"。降级：loss_dict 为空 / 开关关 / 统筹失败 → 保持原
            # 顺序（第一个 ready 即生效），启动/推理路径零回归。
            orchestration_result = None
            if loss_dict and getattr(self._language_tree, "orchestration_enabled", False):
                try:
                    orchestration_result = self._language_tree.cognitive_orchestration(
                        loss_dict, gradient_dict or {})
                    dom_brand = orchestration_result.get("applied_brand")
                    dom_gen = orchestration_result.get("applied_generation")
                    if dom_brand and dom_gen:
                        language_models = sorted(
                            language_models,
                            key=lambda n: 0
                            if (n.model_brand == dom_brand
                                and n.model_generation == dom_gen)
                            else 1)
                        logger.info(
                            "[P445 S2] 认知统筹选代：dominant=%s-%s，已排到加载候选最前",
                            dom_brand, dom_gen)
                    report["orchestration"] = {
                        "dominant_brand": orchestration_result.get("dominant_brand"),
                        "dominant_generation": orchestration_result.get(
                            "dominant_generation"),
                        "applied": orchestration_result.get("orchestration_applied"),
                    }
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("[P445 S2] 认知统筹选代失败（回退原顺序）: %s", e)
                    orchestration_result = None

            for model_node in language_models:
                # 跳过非ready状态的模型
                if model_node.status != "ready":
                    logger.debug("跳过模型 %s：状态为 %s", model_node.model_name, model_node.status)
                    continue

                if model_node.weights_path is None or not model_node.weights_path.exists():
                    logger.debug("模型 %s 权重文件不存在", model_node.model_name)
                    continue

                # [P434] 供应链防护：加载前完整性校验，拒绝则跳过该模型
                if not self._verify_or_skip(str(model_node.weights_path)):
                    logger.warning("模型 %s 因完整性校验未通过被跳过", model_node.model_name)
                    continue

                try:
                    # 用WeightMappingLoader加载
                    if self._mapping_loader is not None:
                        load_report = self._mapping_loader.load_from_file(
                            str(model_node.weights_path), language_model, self.device
                        )
                        if load_report.get("status") == "loaded":
                            report["source"] = f"third_party/{model_node.model_name}"
                            report["status"] = "loaded"
                            report["matched_params"] = len(load_report.get("matched", []))
                            report["skipped_params"] = len(load_report.get("skipped", []))
                            report["shape_mismatch"] = len(load_report.get("shape_mismatch", []))
                            self._load_history.append(report.copy())
                            logger.info("第三方权重加载成功（模型树）: %s", report["source"])
                            return report
                except Exception as e:
                    logger.debug("第三方权重加载失败（模型树）%s: %s", model_node.model_name, e)

        # 2. 回退到checkpoint（通过WeightAutoLoader）
        if self._auto_loader is not None:
            try:
                auto_report = self._auto_loader.auto_load(language_model, "language_region")
                if auto_report.get("status") == "loaded":
                    report["source"] = "checkpoint"
                    report["status"] = "loaded"
                    report["matched_params"] = auto_report.get("loaded_params", 0)
                    self._load_history.append(report.copy())
                    logger.info("Checkpoint权重加载成功")
                    return report
            except Exception as e:
                logger.debug("Checkpoint权重加载失败: %s", e)

        logger.warning("未找到可加载的语言模型权重")
        return report

    def load_model_by_region(
        self,
        target_model: nn.Module,
        target_region: str,
    ) -> Dict[str, Any]:
        """按脑区加载对应类型的第三方模型权重

        Args:
            target_model: 目标脑区的模型
            target_region: 目标脑区名称（language_region/visual_cortex/world_model等）

        Returns:
            加载报告
        """
        if not self._initialized:
            self.initialize(target_model)

        report = {
            "region": target_region,
            "source": None,
            "status": "not_loaded",
            "matched_params": 0,
        }

        if self._language_tree is None:
            logger.warning("模型树未初始化，无法按脑区加载")
            return report

        # 从模型树里找对应脑区的模型
        region_models = self._language_tree.get_models_by_region(target_region)
        logger.info("脑区 %s 找到 %d 个可用模型", target_region, len(region_models))

        for model_node in region_models:
            # 跳过非ready状态的模型
            if model_node.status != "ready":
                logger.debug("跳过模型 %s：状态为 %s", model_node.model_name, model_node.status)
                continue

            if model_node.weights_path is None or not model_node.weights_path.exists():
                logger.debug("模型 %s 权重文件不存在", model_node.model_name)
                continue

            # [P434] 供应链防护：加载前完整性校验，拒绝则跳过该模型
            if not self._verify_or_skip(str(model_node.weights_path)):
                logger.warning("模型 %s 因完整性校验未通过被跳过", model_node.model_name)
                continue

            try:
                # [P415] 根据 load_mode 走不同分支
                load_mode = getattr(model_node, "load_mode", "direct_inject")

                logger.info(
                    "找到适合脑区 %s 的模型：%s（类型：%s，加载模式：%s），权重路径：%s",
                    target_region,
                    model_node.model_name,
                    model_node.model_type,
                    load_mode,
                    model_node.weights_path,
                )
                report["source"] = f"third_party/{model_node.model_name}"
                report["model_type"] = model_node.model_type
                report["load_mode"] = load_mode

                if load_mode == "direct_inject":
                    # 直接灌权重模式：用 WeightMappingLoader 实际加载（[P415] 实测通过）
                    report["status"] = "loading_direct_inject"
                    try:
                        from common.L2_0_tools.modeling.weights.weight_mapping_loader import (
                            WeightMappingLoader, _load_gguf_weights,
                        )

                        mapping_config = getattr(model_node, "mapping_config", None)
                        weights_path = str(model_node.weights_path)
                        if mapping_config and os.path.exists(mapping_config) and os.path.exists(weights_path):
                            target_dim = getattr(model_node, "hidden_dim", 896)
                            mapper = WeightMappingLoader(mapping_config, target_dim=target_dim)

                            # 按文件格式加载源权重
                            fmt = getattr(model_node, "file_format", "gguf")
                            if fmt == "gguf":
                                source_sd = _load_gguf_weights(weights_path, device="cpu")
                            else:
                                from common.L2_0_tools.modeling.weights.weight_mapping_loader import load_weights_from_file
                                source_sd = load_weights_from_file(weights_path, device="cpu")

                            # 映射 + 灌入目标模型
                            new_sd, load_report = mapper.load_weights(source_sd, target_model, device="cpu")
                            target_model.load_state_dict(new_sd)

                            report["status"] = "direct_inject_loaded"
                            report["mapping_config"] = mapping_config
                            report["matched"] = mapper.stats["matched_params"]
                            report["projected"] = mapper.stats["projected_params"]
                            report["skipped"] = mapper.stats["skipped_params"]
                            report["missing"] = mapper.stats["missing_params"]
                            logger.info(
                                "直接灌权重完成：%s（匹配=%d 投影=%d 跳过=%d 缺失=%d）",
                                model_node.model_name,
                                mapper.stats["matched_params"],
                                mapper.stats["projected_params"],
                                mapper.stats["skipped_params"],
                                mapper.stats["missing_params"],
                            )
                        else:
                            report["status"] = "direct_inject_no_files"
                            logger.warning(
                                "直接灌权重：缺映射配置或权重文件（mapping=%s weights=%s）",
                                mapping_config, weights_path,
                            )
                    except Exception as e:
                        report["status"] = "direct_inject_failed"
                        logger.warning("直接灌权重模式失败：%s", e)
                elif load_mode == "bridge":
                    # 外挂桥接模式：动态导入桥接类，实例化接入
                    bridge_class_path = getattr(model_node, "bridge_class", None)
                    bridge_class = self._import_bridge_class(bridge_class_path)

                    if bridge_class:
                        report["status"] = "bridge_imported"
                        report["bridge_class"] = bridge_class.__name__
                        logger.info("桥接模式：成功导入桥接类 %s", bridge_class.__name__)

                        # 实际实例化桥接类
                        try:
                            bridge_instance = bridge_class(
                                encoder_path=str(model_node.weights_path),
                                hidden_dim=getattr(model_node, "hidden_dim", 256),
                            )
                            report["status"] = "bridge_instantiated"
                            report["bridge_instance"] = type(bridge_instance).__name__
                            logger.info("桥接模式：成功实例化桥接类 %s", type(bridge_instance).__name__)
                            # TODO: 把 bridge_instance 注册到全脑引擎里
                        except Exception as e:
                            report["status"] = "bridge_instantiate_failed"
                            logger.warning("桥接模式：实例化失败 %s", e)
                    else:
                        report["status"] = "bridge_import_failed"
                        logger.warning("桥接模式：导入桥接类失败 %s", bridge_class_path)
                else:
                    report["status"] = "unknown_load_mode"

                return report
            except Exception as e:
                logger.debug("模型 %s 加载失败: %s", model_node.model_name, e)

        logger.warning("脑区 %s 未找到可加载的第三方权重", target_region)
        return report

    @staticmethod
    def _import_bridge_class(bridge_class_path: str):
        """[P415] 根据完整路径动态导入桥接类

        Args:
            bridge_class_path: 完整导入路径，如 "common.L4_0_engines.training.learning_tree.laya_bridge.LayaDecisionBridge"

        Returns:
            桥接类（未实例化）
        """
        if not bridge_class_path:
            return None

        try:
            # 最后一个点前面是模块，后面是类名
            module_path, class_name = bridge_class_path.rsplit(".", 1)
            import importlib
            module = importlib.import_module(module_path)
            bridge_class = getattr(module, class_name)
            logger.info("动态导入桥接类成功：%s", bridge_class_path)
            return bridge_class
        except Exception as e:
            logger.warning("动态导入桥接类失败：%s，错误：%s", bridge_class_path, e)
            return None

    # ---------------------------------------------------------------
    # [P434] 权重完整性校验（供应链防护：第三方权重 sha256 白名单）
    # ---------------------------------------------------------------
    def verify_weight_integrity(self, weights_path: str) -> Dict[str, Any]:
        """校验权重文件完整性（sha256 白名单，配置驱动）

        配置：configs/model/weight_integrity.yaml（config_router 自动注册为 model_weight_integrity）
        规则：
          - 白名单登记的文件：哈希不匹配 → strict 拒绝 / warn 告警
          - 未登记的文件：一律告警（unknown），不阻断（避免未登记文件全部被挡）

        Args:
            weights_path: 权重文件路径（绝对或相对项目根）

        Returns:
            {"status": "ok"|"rejected"|"warning"|"unknown"|"skipped", "reason": ...}
        """
        if not weights_path:
            return {"status": "skipped", "reason": "empty_path"}

        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            cfg = load_yaml_config("model_weight_integrity", required=False)
        except Exception:  # noqa: BLE001
            cfg = None
        if not cfg:
            return {"status": "skipped", "reason": "no_config"}

        integrity = cfg.get("weight_integrity") or {}
        if not integrity.get("enabled", True):
            return {"status": "skipped", "reason": "disabled"}
        mode = integrity.get("mode", "strict")

        # 归一化为相对项目根的路径，与白名单条目对齐
        abs_path = os.path.abspath(weights_path)
        try:
            from common.L1_0_definitions.constants import PROJECT_ROOT
            project_root = str(PROJECT_ROOT)
        except Exception:  # noqa: BLE001
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.dirname(
                        os.path.dirname(os.path.abspath(__file__))))))))))))
        try:
            rel_path = os.path.relpath(abs_path, project_root).replace("\\", "/")
        except Exception:  # noqa: BLE001
            rel_path = weights_path

        allowlist = integrity.get("allowlist") or []
        entry = None
        for item in allowlist:
            if item.get("path", "").replace("\\", "/") == rel_path:
                entry = item
                break

        if entry is None:
            logger.warning("[P434] 权重文件未登记白名单（unknown，放行）: %s", rel_path)
            return {"status": "unknown", "reason": "not_in_allowlist", "path": rel_path}

        expected = (entry.get("sha256") or "").strip().lower()
        if not expected:
            logger.warning("[P434] 白名单条目缺 sha256（跳过校验）: %s", rel_path)
            return {"status": "unknown", "reason": "no_sha256", "path": rel_path}

        # 流式计算哈希（大文件不全载内存）
        try:
            h = hashlib.sha256()
            with open(abs_path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            actual = h.hexdigest()
        except OSError as e:
            logger.warning("[P434] 权重文件读取失败: %s（%s）", rel_path, e)
            return {"status": "rejected", "reason": "unreadable", "path": rel_path}

        if actual == expected:
            logger.info("[P434] 权重完整性校验通过: %s", rel_path)
            return {"status": "ok", "reason": "hash_match", "path": rel_path}

        logger.warning(
            "[P434] 权重完整性校验失败（可能被篡改/投毒）: %s 期望=%s 实际=%s",
            rel_path, expected, actual,
        )
        if mode == "strict":
            return {"status": "rejected", "reason": "hash_mismatch", "path": rel_path}
        return {"status": "warning", "reason": "hash_mismatch", "path": rel_path}

    def verify_weight_probe(self, weights_path: str) -> Dict[str, Any]:
        """[P439 O6] 关键段行为探针（动态探针：细粒度抽查）

        在静态 sha256 之上，对权重文件的关键段（头/中/尾）做细粒度指纹抽查，
        比全文件哈希更能定位"哪一段被替换"；probes 表无条目时放行（零回归）。

        配置：configs/model/weight_integrity.yaml → weight_integrity.probes
        规则：
          - 未登记探针的文件：unknown 放行（不阻断）
          - 段指纹任一不匹配：rejected（strict）/ warning
        """
        if not weights_path:
            return {"status": "skipped", "reason": "empty_path"}
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            cfg = load_yaml_config("model_weight_integrity", required=False)
        except Exception:  # noqa: BLE001
            cfg = None
        if not cfg:
            return {"status": "skipped", "reason": "no_config"}
        probes = (cfg.get("weight_integrity") or {}).get("probes") or []
        if not probes:
            return {"status": "skipped", "reason": "no_probes"}

        abs_path = os.path.abspath(weights_path)
        try:
            from common.L1_0_definitions.constants import PROJECT_ROOT
            project_root = str(PROJECT_ROOT)
        except Exception:  # noqa: BLE001
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__)))))))))))
        try:
            rel_path = os.path.relpath(abs_path, project_root).replace("\\", "/")
        except Exception:  # noqa: BLE001
            rel_path = weights_path

        entry = None
        for item in probes:
            if item.get("path", "").replace("\\", "/") == rel_path:
                entry = item
                break
        if entry is None:
            return {"status": "unknown", "reason": "no_probe_entry", "path": rel_path}

        segments = entry.get("segments") or []
        if not segments:
            return {"status": "unknown", "reason": "no_segments", "path": rel_path}

        try:
            size = os.path.getsize(abs_path)
        except OSError as e:
            return {"status": "rejected", "reason": "unreadable", "path": rel_path}

        mode = (cfg.get("weight_integrity") or {}).get("mode", "strict")
        for seg in segments:
            offset = int(seg.get("offset", 0))
            length = int(seg.get("length", 1024))
            expected = (seg.get("sha256") or "").strip().lower()
            if not expected:
                continue
            try:
                with open(abs_path, "rb") as f:
                    if offset < 0:
                        f.seek(size + offset)
                    else:
                        f.seek(offset)
                    actual = hashlib.sha256(f.read(length)).hexdigest()
            except OSError as e:
                return {"status": "rejected", "reason": "unreadable", "path": rel_path}
            if actual != expected:
                logger.warning(
                    "[P439 O6] 探针段指纹不匹配（%s/%s）: %s 期望=%s 实际=%s",
                    seg.get("name", "?"), rel_path, seg.get("name", "?"),
                    expected, actual,
                )
                if mode == "strict":
                    return {"status": "rejected",
                            "reason": "probe_mismatch",
                            "path": rel_path, "segment": seg.get("name")}
                return {"status": "warning", "reason": "probe_mismatch",
                        "path": rel_path, "segment": seg.get("name")}
        logger.info("[P439 O6] 权重关键段探针校验通过: %s", rel_path)
        return {"status": "ok", "reason": "probe_match", "path": rel_path}

    def _verify_or_skip(self, weights_path: str) -> bool:
        """加载前校验钩子：返回 False 表示拒绝加载（跳过该模型）"""
        result = self.verify_weight_integrity(weights_path)
        if result.get("status") == "rejected":
            logger.warning("[P434] 拒绝加载未通过完整性校验的权重: %s", result.get("path"))
            return False
        # [P439 O6] 动态探针：probes 表有条目才生效，无条目 unknown/skipped 放行
        probe = self.verify_weight_probe(weights_path)
        if probe.get("status") == "rejected":
            logger.warning("[P439] 拒绝加载探针校验失败（关键段疑似被替换）: %s", probe.get("path"))
            return False
        return True

    def generation_cycle(
        self,
        language_model: nn.Module,
        step: int,
        interval: int = 500,
    ) -> Dict[str, Any]:
        """语言模型树世代循环

        Args:
            language_model: 语言模型
            step: 当前训练步数
            interval: 世代切换间隔

        Returns:
            世代循环报告
        """
        if self._language_tree is None:
            return {"status": "tree_not_initialized"}

        if step <= 0 or step % interval != 0:
            return {"status": "skipped"}

        try:
            brands = self._language_tree.get_brands()
            if not brands:
                return {"status": "no_brands"}

            brand_idx = (step // interval) % len(brands)
            brand = brands[brand_idx]
            gens = self._language_tree.get_generations(brand)

            if not gens:
                return {"status": "no_generations", "brand": brand}

            gen_idx = (step // interval) % len(gens)
            generation = gens[gen_idx]

            results = self._language_tree.load_generation(
                brand, generation, language_model, self.device
            )

            self._current_generation = f"{brand}-{generation}"
            report = {
                "status": "executed",
                "brand": brand,
                "generation": generation,
                "loaded": sum(results),
                "total": len(results),
            }
            logger.info("世代循环: %s, 加载 %d/%d", self._current_generation, sum(results), len(results))
            return report

        except Exception as e:
            logger.warning("世代循环失败: %s", e)
            return {"status": "error", "error": str(e)}

    def parameter_diffusion(
        self,
        language_model: nn.Module,
        components: Dict[str, nn.Module],
        step: int,
    ) -> Dict[str, Any]:
        """参数扩散（语言区域 -> 全脑）

        Args:
            language_model: 语言模型（源）
            components: 全脑组件字典
            step: 当前训练步数

        Returns:
            扩散报告
        """
        if self._diffusion_engine is None:
            return {"status": "engine_not_initialized"}

        interval = getattr(self._diffusion_engine, 'diffusion_interval', 100)
        if step <= 0 or step % interval != 0:
            return {"status": "skipped"}

        try:
            # 从语言模型提取语义向量
            semantic_vec = None
            if hasattr(language_model, 'embedding') and hasattr(language_model.embedding, 'weight'):
                semantic_vec = language_model.embedding.weight.mean(dim=0, keepdim=True).detach()
            if semantic_vec is None:
                semantic_vec = torch.randn(1, 1024, device=self.device)

            # 提取目标脑区
            brain_regions = {}
            for cname, comp in components.items():
                if any(k in cname for k in ['cognitive', 'matrix', 'multimodal', 'world', 'vision', 'auditory']):
                    brain_regions[cname] = comp

            if not brain_regions:
                return {"status": "no_targets"}

            diffusion_losses = self._diffusion_engine.diffuse_all(
                semantic_vectors=semantic_vec,
                brain_regions=brain_regions,
                step=step,
            )

            report = {
                "status": "executed",
                "targets": len(diffusion_losses),
                "total_loss": float(sum(diffusion_losses.values())) if diffusion_losses else 0.0,
            }
            logger.info("参数扩散: %d个目标, 总损失%.4f", report["targets"], report["total_loss"])
            return report

        except Exception as e:
            logger.warning("参数扩散失败: %s", e)
            return {"status": "error", "error": str(e)}

    def cleanse_weights(self, weights_path: str) -> Dict[str, Any]:
        """权重清洗（预留接口）

        Args:
            weights_path: 权重文件路径

        Returns:
            清洗报告
        """
        if not self.enable_cleansing or self._sanitizer is None:
            return {"status": "cleansing_disabled"}

        try:
            # [2026-10-04] 实现原 TODO：完整的权重清洗流程（文件级）。
            # 1. 格式验证  2. 异常值检测  3. 归一化判定
            import torch as _torch
            from pathlib import Path as _P
            p = _P(weights_path)
            if not p.exists():
                return {"status": "error", "error": f"weights path not found: {weights_path}"}

            # 1. 格式验证：能加载且为 dict
            suffix = p.suffix.lower()
            if suffix in (".pt", ".pth", ".bin"):
                sd = _torch.load(str(p), map_location="cpu", weights_only=True)
            else:
                raise ValueError(f"unsupported weight format: {suffix}")
            if not isinstance(sd, dict):
                raise ValueError("state_dict must be a dict")

            # 2. 异常值检测（NaN / Inf）
            stats = {"tensor_count": len(sd), "nan_count": 0, "inf_count": 0}
            for v in sd.values():
                t = _torch.as_tensor(v) if not isinstance(v, _torch.Tensor) else v
                if not _torch.is_floating_point(t):
                    continue
                stats["nan_count"] += int(_torch.isnan(t).sum().item())
                stats["inf_count"] += int(_torch.isinf(t).sum().item())

            # 3. 归一化判定：无 NaN/Inf 视为 clean
            clean = (stats["nan_count"] == 0 and stats["inf_count"] == 0)
            logger.info("权重清洗: %s -> %s", weights_path, stats)
            return {
                "status": "executed",
                "path": weights_path,
                "clean": clean,
                **stats,
            }
        except Exception as e:
            logger.warning("权重清洗失败: %s", e)
            return {"status": "error", "error": str(e)}

    def get_status(self) -> Dict[str, Any]:
        """获取协调器状态

        Returns:
            状态字典
        """
        return {
            "initialized": self._initialized,
            "current_generation": self._current_generation,
            "load_history_count": len(self._load_history),
            "components": {
                "auto_loader": self._auto_loader is not None,
                "mapping_loader": self._mapping_loader is not None,
                "language_tree": self._language_tree is not None,
                "diffusion_engine": self._diffusion_engine is not None,
                "sanitizer": self._sanitizer is not None,
            },
            "recent_loads": self._load_history[-3:] if self._load_history else [],
        }


# 全局单例
_unified_weight_loader = None


def get_unified_weight_loader(
    checkpoint_root: str = path_canon.canonicalize("data/checkpoints"),
    third_party_root: str = path_canon.canonicalize("data/models"),
    **kwargs,
) -> UnifiedWeightLoader:
    """获取统一权重加载协调器单例"""
    global _unified_weight_loader
    if _unified_weight_loader is None:
        _unified_weight_loader = UnifiedWeightLoader(
            checkpoint_root, third_party_root, **kwargs
        )
    return _unified_weight_loader

