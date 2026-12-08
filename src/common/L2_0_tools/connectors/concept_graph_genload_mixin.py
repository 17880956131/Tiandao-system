# -*- coding: utf-8 -*-
"""
ConceptGraphGenLoadMixin — [P877] 训练→推理闭环第一段：orchestrator_unified 概念权重加载

P168 Mixin 扩展：把"从 WeightRegistry 世代记录加载训练产物概念权重到
ConceptGraphIntegration"的方法从 BootstrapWiringAdapter 主类拆出，避免主文件
突破 1000 行代码长度阈值（规则 G / P168）。

依赖（由宿主 BootstrapWiringAdapter 通过 self 提供上下文，本 Mixin 不持有状态）：
  - 无实例状态；方法仅接收 bt（bootstrap orchestrator）与 instance（ConceptGraphIntegration）。

纪律：
  - 复用现有 WeightRegistry 世代索引（list_generations / get_generation_path），不新造加载器；
  - 引用式世代记录的 file 相对 data/weights 解析（P382 走 path_canon）；
  - 任何失败只告警、保持初始化权重，绝不阻断推理装配主链；
  - 组件专属键不压入共享 self_assembling_model CognitiveWeightStack（避免污染叠加 blend）。
"""

import logging
import os
from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger("bootstrap_adapter.concept_graph_genload")


class ConceptGraphGenLoadMixin:
    """为 BootstrapWiringAdapter 提供 orchestrator_unified 概念图世代加载 post_init。"""

    def _load_orchestrator_concept_graph_post_init(self, bt, instance) -> None:
        """从 orchestrator_unified 世代记录把训练产物概念权重加载到 ConceptGraphIntegration。

        Args:
            bt: bootstrap orchestrator（此处未直接使用，保持与其它 post_init 签名一致）
            instance: wiring 规则装配出的 ConceptGraphIntegration 实例
        """
        if instance is None:
            return
        gen_num = 0
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            from common.L5_0_core.path_canon import path_canon

            registry = WeightRegistry()
            # __init__ 只定位路径不读盘，显式 load() 把世代索引 YAML 载入（复用既有机制）
            try:
                registry.load()
            except Exception as e:  # noqa: BLE001
                handle_init_error("concept_graph_genload", e, logger=_logger)
                _logger.debug("_load_orchestrator_concept_graph_post_init 操作失败: %s", e)
            gens = registry.list_generations("orchestrator_unified")
            if not gens:
                print("  ✅ ConceptGraphIntegration 已装配（orchestrator_unified 无世代记录，保持初始化权重）")
                return

            latest = gens[-1]
            gen_num = latest.get("generation", 0)
            raw = (latest.get("file") or "").replace("\\", "/")

            # 候选1: registry 世代目录；候选2: 引用式相对 data/weights；候选3: 相对项目根；候选4: 绝对路径
            candidates = []
            reg_path = registry.get_generation_path("orchestrator_unified", gen_num)
            if reg_path:
                candidates.append(reg_path)
            if raw:
                candidates.append(str(PROJECT_ROOT / path_canon.canonicalize(os.path.join("data", raw))))
                candidates.append(str(PROJECT_ROOT / raw))
                candidates.append(raw)
            ckpt_path = next((p for p in candidates if p and os.path.isfile(p)), None)

            if ckpt_path is None:
                print(f"  ⚠ ConceptGraph 世代 g{gen_num} 权重文件未找到: {raw}（保持初始化权重，不阻断）")
                return

            import torch
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception as e:  # noqa: BLE001
                handle_init_error("concept_graph_genload", e, logger=_logger)
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

            comp_sd = ckpt.get("component_state_dicts", {}) if isinstance(ckpt, dict) else {}
            sd = comp_sd.get("concept_graph")
            if sd is None:
                print(f"  ⚠ ConceptGraph 世代 g{gen_num} 缺 component_state_dicts.concept_graph（保持初始化权重）")
                return

            miss, unexpected = instance.load_state_dict(sd, strict=False)
            instance.eval()
            # 加载诊断挂在实例上，供 report / 隔离探针读取（此处不触发前向，不喂占位数据）
            instance._p877_loaded = True
            instance._p877_gen = gen_num
            instance._p877_missing = list(miss)
            instance._p877_unexpected = list(unexpected)
            emb = getattr(instance, "concept_embeddings", None)
            norm = float(emb.detach().abs().sum().item()) if emb is not None else 0.0
            ok = len(miss) == 0 and len(unexpected) == 0
            print(f"  ✅ ConceptGraph 世代 g{gen_num} 已加载 ({os.path.basename(ckpt_path)}): "
                  f"缺失={len(miss)} 多余={len(unexpected)} 嵌入L1和={norm:.4f} "
                  f"{'严格匹配' if ok else '⚠存在键差'}")
        except Exception as e:  # noqa: BLE001
            handle_init_error("concept_graph_genload", e, logger=_logger)
            _logger.warning("ConceptGraph 世代加载失败 g%s: %s", gen_num, e)
            print(f"  ⚠ ConceptGraph 世代加载失败（保持初始化权重，不阻断）: {e}")
