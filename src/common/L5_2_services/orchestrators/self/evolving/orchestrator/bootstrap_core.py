# -*- coding: utf-8 -*-
"""
SelfEvolvingOrchestrator Bootstrap 核心方法 Mixin
从 bootstrap.py 中提取 bootstrap() 方法以控制文件行数
"""
import time
import logging
from typing import Dict, Any, Optional
from pathlib import Path

import numpy as np
import torch

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from common.L4_0_engines.modeling import SelfAssemblingModel
from common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline import (
    TrainingLogReplay, WeightStackPipeline, SelfOrganizingSystem,
)
from common.L2_0_tools.connectors.bootstrap_adapter import BootstrapWiringAdapter
from common.L5_2_services.health.monitor import get_health_monitor
from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger(__name__)


class SelfEvolvingOrchestratorBootstrapCoreMixin:
    """(P37 审计：从SelfEvolvingOrchestratorBootstrapMixin中提取的bootstrap核心方法Mixin，包含bootstrap()方法，用于控制文件行数。)"""

    def bootstrap(self, from_seed: int = None, mode: str = "language_understanding") -> dict:
        report = {"hardware": {}, "model": {}, "weights": {}, "system": {}}

        # CPU 性能优化（在模型创建前调用，效果最佳）
        try:
            from common.L2_0_tools.perf import optimize_for_cpu
            cpu_settings = optimize_for_cpu()
            report["cpu_optimization"] = cpu_settings
            _logger.info("CPU 性能优化已应用")
        except Exception as e:  # noqa: BLE001
            handle_init_error("bootstrap_core", e, logger=_logger)
            _logger.debug("CPU 性能优化应用失败: %s", e)

        print("  ── 自组装模型 ──")

        # 方案3: 模型驱动组装 — 先扫描预训练模型，提取架构 spec
        # [P1-fix 2026-07-29] 改为语言模型树（多模型架构叠加合并）
        _model_spec = None
        _language_tree_result = None
        try:
            from common.L2_0_tools.seeds.pretrained_inject import (
                scan_pretrained_models, extract_model_spec,
                build_language_model_tree,
            )
            from pathlib import Path as _Path
            import yaml as _yaml

            from common.L3_0_base.config.config_router import load_yaml_config
            _train_cfg = load_yaml_config(
                "services_training_unified_unified_training", required=False) or {}
            if _train_cfg:
                _import_mode = _train_cfg.get("import_mode", "realtime")

                if _import_mode == "hybrid":
                    _seed_cfg = _train_cfg.get("seed_model", {})
                    _search_paths_raw = _seed_cfg.get("search_paths", ["."])
                    _project_root = _Path(__file__).resolve().parents[7]
                    _search_paths = []
                    for _sp in _search_paths_raw:
                        _p = _Path(_sp)
                        if not _p.is_absolute():
                            _p = _project_root / _sp
                        _search_paths.append(str(_p))

                    _seed_models = scan_pretrained_models(_search_paths, model=None, sort_by_match=False)
                    # [补丁19 2026-08-04] 种子自动扫描注册：扫描结果回流 weight_registry.yaml
                    # 配置驱动（auto_scan.yaml weights 段），L8 降级：失败仅 warning 不中断
                    try:
                        from common.L2_0_tools.seeds.seed_auto_register import run as _auto_register_run
                        _reg = _auto_register_run()
                        if _reg.get("added"):
                            print(f"  📝 种子自动登记: +{len(_reg['added'])} 条（{', '.join(_reg['added'][:3])}...）")
                    except Exception as _reg_e:  # noqa: BLE001
                        handle_init_error("bootstrap_core", _reg_e, logger=_logger)
                        _logger.warning("种子自动扫描注册跳过: %s", str(_reg_e)[:80])
                    # [P561-循环解] 语言树懒加载：启动不 merge 大权重。
                    # 实测：语言模型树 merge（multimodal_encode 分支）冷加载 13~16GB →
                    # 进程无声退出 → 守护重启循环（每 8~20 分钟一轮）。配置
                    # language_model_tree.yaml loading_strategy.lazy_load=true（默认懒）
                    # → 启动跳过 merge，model_spec=None → SelfAssemblingModel 走硬件
                    # 驱动自研组装（训练/推理按需再建语言树，符合 lazy_load 语义）。
                    _lazy_tree = True
                    try:
                        _lt_cfg = load_yaml_config("language_model_tree", required=False) or {}
                        _lazy_tree = bool(
                            (_lt_cfg.get("loading_strategy") or {}).get("lazy_load", True))
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("bootstrap_core", e, logger=_logger)
                        _lazy_tree = True
                    if _lazy_tree:
                        print("  ⏳ 语言模型树懒加载（启动跳过 merge，需时再建）")
                        _model_spec = None
                        _language_tree_result = {}
                    elif _seed_models:
                        # [语言模型树] 多预训练模型架构叠加合并
                        # 重复合并、差异并列、统一空间、统筹优化
                        print(f"  🌳 语言模型树构建: 发现 {len(_seed_models)} 个种子模型")
                        try:
                            _language_tree_result = build_language_model_tree(_seed_models)
                            _model_spec = _language_tree_result.get("model_spec")
                            _tree = _language_tree_result.get("tree_structure", {})

                            if _model_spec:
                                print(f"     📐 语言模型树合并完成:")
                                print(f"        d_model={_model_spec['d_model']}, "
                                      f"n_heads={_model_spec['n_heads']}, "
                                      f"n_layers={_model_spec['n_layers']}, "
                                      f"vocab={_model_spec['vocab_size']}")
                                print(f"        共性方向: {_model_spec.get('common_directions', [])}")
                                print(f"        差异方向: {_model_spec.get('distinct_directions', [])}")
                                print(f"        分支数: {_model_spec.get('tree_branches_count', 0)}")
                                print(f"        合并哲学: {_tree.get('merge_philosophy', '')}")
                                for _br in _tree.get("branches", [])[:5]:
                                    _contrib = _br.get("contributes", {})
                                    print(f"        - {_br['name']}: "
                                          f"directions={_br.get('directions', [])} "
                                          f"role={_contrib.get('role', '?')} "
                                          f"ratio={_contrib.get('contribution_ratio', 0):.2f}")
                            else:
                                print(f"     ⚠ 语言模型树构建失败，降级到单模型 spec")
                                _best_seed = _seed_models[0]
                                _model_spec = extract_model_spec(
                                    _best_seed["path"], format_hint=_best_seed["format"]
                                )
                        except Exception as _tree_e:  # noqa: BLE001
                            handle_init_error("bootstrap_core", _tree_e, logger=_logger)
                            import traceback as _tb
                            print(f"     ⚠ 语言模型树构建异常: {_tree_e}")
                            _tb.print_exc()
                            # 降级到单模型 spec
                            _best_seed = _seed_models[0]
                            try:
                                _model_spec = extract_model_spec(
                                    _best_seed["path"], format_hint=_best_seed["format"]
                                )
                            except Exception as e:  # noqa: BLE001
                                handle_init_error("bootstrap_core", e, logger=_logger)
                                _model_spec = None
                    else:
                        print(f"  ⚠ 未发现种子模型, search_paths={_search_paths}")
        except Exception as _e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _e, logger=_logger)
            import traceback as _tb
            print(f"  ⚠ 模型 spec 提取整体异常: {_e}")
            _tb.print_exc()
            _logger.debug("模型 spec 提取跳过: %s", _e)

        self.model = SelfAssemblingModel(
            hardware=self.hardware, model_spec=_model_spec
        )
        report["model"] = self.model.architecture_spec
        # 记录语言模型树信息到 report
        if _language_tree_result:
            report["language_model_tree"] = _language_tree_result.get("tree_structure", {})
        specs = self.model.architecture_spec
        _mode = specs.get("assembly_mode", "hardware_driven")
        print(f"  组装模式: {_mode}")
        print(f"  d_model={specs['d_model']}, n_heads={specs['n_heads']}, "
              f"n_layers={specs.get('n_layers', 1)}, "
              f"vocab={specs['vocab_size']}, params={specs['total_params']:,}")
        print(f"  layers: {specs['layers']}")

        # [P274 统一词表] 全脑语言侧恒 char 2048（P94/补丁5 定案）：
        # 不再从语言模型树 GGUF 加载 BPE 词表、不再向模型 spec 对齐，
        # tokenizer 显式对齐 unified_vocab_freq.json（char 2048），
        # 防止 bridge 训练(2048) 与生成侧(BPE 50000) 词表分叉。
        try:
            from common.L1_0_definitions.config.vocab_config import (
                get_vocab_capacity)
            from common.L4_0_engines.language.tokenizer.tokenizer import (
                get_tokenizer)
            _tokenizer = get_tokenizer()
            _tokenizer.load()  # 从 unified_vocab_freq.json 重建 char 表
            _target_vocab = int(get_vocab_capacity())
            print(f"  📖 Tokenizer 统一词表: char {_tokenizer.vocab_size} "
                  f"(P94 freq 表, bridge/SAM 共用 {_target_vocab})")
            report["tokenizer"] = {
                "vocab_size": _tokenizer.vocab_size,
                "aligned_to_model": True,
                "source": "unified_char",
            }
        except Exception as _tok_e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _tok_e, logger=_logger)
            _logger.warning("Tokenizer 统一词表同步失败: %s", _tok_e)
            report["tokenizer"] = {"aligned_to_model": False,
                                     "error": str(_tok_e)}

        print("\n  ── 权重初始化 ──")
        weight_loaded = False

        # ── import_mode: hybrid — 预训练种子注入（语言模型树批量注入）──
        # [P897 懒加载] seed_model.lazy=true → 启动跳过种子注入（零权重装配），
        # 训练/推理首次经 _ensure_lazy_weights() 按需加载（切片按需加载理念）。
        class _LazySeedSkipped(Exception):
            """内部哨兵：种子注入懒加载跳过（非错误）"""

        try:
            from common.L2_0_tools.seeds.pretrained_inject import (
                inject_pretrained_weights, scan_pretrained_models,
                inject_language_model_tree_weights,
            )
            from pathlib import Path as _Path
            import yaml as _yaml

            from common.L3_0_base.config.config_router import load_yaml_config
            _train_cfg = load_yaml_config(
                "services_training_unified_unified_training", required=False) or {}
            _seed_lazy = bool((_train_cfg.get("seed_model") or {}).get("lazy", False))
            if _seed_lazy:
                print("  ⏳ 权重懒加载: 启动跳过种子注入（P897，需时再建）")
                self._lazy_weights_pending = True
                raise _LazySeedSkipped()
            if _train_cfg:
                _import_mode = _train_cfg.get("import_mode", "realtime")

                if _import_mode == "hybrid":
                    _seed_cfg = _train_cfg.get("seed_model", {})
                    _max_tensors = _seed_cfg.get("max_tensors", 0)

                    _project_root = _Path(__file__).resolve().parents[7]
                    _search_paths_raw = _seed_cfg.get("search_paths", ["."])
                    _search_paths = []
                    for _sp in _search_paths_raw:
                        _p = _Path(_sp)
                        if not _p.is_absolute():
                            _p = _project_root / _sp
                        _search_paths.append(str(_p.resolve()))

                    # [v19] 种子模型存在性验证 + 架构匹配度排序
                    _models = scan_pretrained_models(_search_paths, model=self.model)
                    if not _models:
                        _logger.warning(
                            "hybrid模式：搜索路径 %s 中未发现任何种子模型，自动降级为 realtime",
                            _search_paths,
                        )
                    elif _language_tree_result:
                        # [语言模型树] 批量注入所有分支权重
                        # 主干分支（d_model 最大）直接注入，增强分支 SVD 降维补充
                        print(f"  🌳 语言模型树权重注入: "
                              f"{len(_language_tree_result.get('source_models', []))} 个分支")
                        _tree_inject = inject_language_model_tree_weights(
                            self.model, _language_tree_result, max_tensors=_max_tensors
                        )
                        if _tree_inject.get("success"):
                            print(f"     ✅ 树权重注入成功: "
                                  f"{_tree_inject['branches_injected']}/"
                                  f"{len(_language_tree_result.get('source_models', []))} "
                                  f"分支, 总张量={_tree_inject['total_tensors_loaded']}")
                            for _br in _tree_inject.get("branch_reports", [])[:5]:
                                if _br.get("loaded", 0) > 0:
                                    print(f"        - {_br['name']} "
                                          f"(directions={_br.get('directions', [])}): "
                                          f"loaded={_br['loaded']} "
                                          f"adapted={_br.get('adapted', 0)}")
                            report["weights"]["source"] = "language_model_tree"
                            report["weights"]["branches_injected"] = _tree_inject["branches_injected"]
                            report["weights"]["total_tensors"] = _tree_inject["total_tensors_loaded"]
                            report["weights"]["branch_reports"] = _tree_inject.get("branch_reports", [])
                            weight_loaded = True
                        else:
                            print(f"     ⚠️ 树权重注入失败: {_tree_inject.get('error', 'unknown')}")
                            # 降级到单模型注入
                            _best = _models[0]
                            _result = inject_pretrained_weights(
                                self.model, _best["path"],
                                format_hint=_best["format"],
                                max_tensors=_max_tensors,
                                enable_adaptation=True,
                            )
                            if _result["success"]:
                                print(f"     ✅ 降级单模型注入: "
                                      f"{_result['loaded_count']}/{_result['tensor_count']} 张量")
                                report["weights"]["source"] = f"pretrained_{_best['format']}"
                                weight_loaded = True
                    else:
                        # 无语言模型树，降级到单模型注入
                        _best = _models[0]
                        _match_score = _best.get("match_score", 0)
                        print(f"  🌱 预训练种子注入 (hybrid模式, 单模型降级)")
                        print(f"     选用: {_best['name']} "
                              f"({_best['format']} {_best.get('quant_format','')}, "
                              f"{_best['size_mb']}MB, match={_match_score:.0%})")

                        if _match_score < 0.1:
                            print(f"     ⚠️ 直接匹配度低 ({_match_score:.0%})，尝试架构适配层降维注入...")
                            _result = inject_pretrained_weights(
                                self.model, _best["path"],
                                format_hint=_best["format"],
                                max_tensors=_max_tensors,
                                enable_adaptation=True,
                            )
                            if _result["success"] and _result.get("adapted_count", 0) > 0:
                                print(f"     ✅ 降维注入成功: {_result['loaded_count']}/{_result['tensor_count']} "
                                      f"张量 (其中 {_result['adapted_count']} 个经 SVD 降维)")
                                report["weights"]["source"] = f"pretrained_adapted_{_best['format']}"
                                report["weights"]["quant_format"] = _result.get("quant_format")
                                report["weights"]["format"] = _best["format"]
                                report["weights"]["match_score"] = _match_score
                                report["weights"]["adapted_count"] = _result["adapted_count"]
                                weight_loaded = True
                            else:
                                print(f"     ⚠️ 降维注入未生效，GGUF大模型用作教师蒸馏")
                                report["weights"]["source"] = "hybrid_teacher_only"
                                report["weights"]["teacher_model"] = _best["name"]
                                report["weights"]["match_score"] = _match_score
                        else:
                            _result = inject_pretrained_weights(
                                self.model, _best["path"],
                                format_hint=_best["format"],
                                max_tensors=_max_tensors,
                            )
                            if _result["success"]:
                                print(f"     ✅ 注入成功: {_result['loaded_count']}/{_result['tensor_count']} "
                                      f"张量 ({_result['param_count']:,} 参数)")
                                report["weights"]["source"] = f"pretrained_{_best['format']}"
                                report["weights"]["quant_format"] = _result.get("quant_format")
                                report["weights"]["format"] = _best["format"]
                                report["weights"]["match_score"] = _match_score
                                weight_loaded = True
                            else:
                                print(f"     ⚠️ 注入未生效: {_result.get('error', 'unknown')}")
        except _LazySeedSkipped as e:
            _logger.debug("bootstrap 操作失败: %s", e)  # [P897 懒加载] 种子注入推迟到需时再建（训练/推理首次）
        except Exception as _e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _e, logger=_logger)
            _logger.debug("预训练种子注入跳过: %s", _e)

        # B2: WholeBrainCheckpoint — 统一检查点（主路径，替代旧 WeightRegistry + torch.load）────
        # [P897 懒加载] 启动零权重加载：跳过检查点/降级/冷启动，需时再建
        if getattr(self, '_lazy_weights_pending', False):
            print("  ⏳ 权重懒加载模式: 启动零权重（跳过检查点/冷启动），训练/推理首次按需加载")
            weight_loaded = False
            report["weights"]["source"] = "lazy_pending"
            report["weights"]["lazy"] = True
        elif not weight_loaded:
            try:
                from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import \
                    WholeBrainCheckpoint
                wbc = WholeBrainCheckpoint(
                    checkpoint_dir=str(PROJECT_ROOT / "data" / "checkpoints"),
                    max_checkpoints=5,
                )
                state = wbc.load_latest()
                if state is not None:
                    self.model.load_state_dict(state["model_sd"], strict=False)
                    restored = wbc.restore_model(
                        self.model,
                        extensions=getattr(self, '_extension_modules', None),
                    )
                    meta = state["meta"]
                    self.replay.current_step = int(meta.get("step", 0))
                    self.replay._seed = int(meta.get("seed", 9999))
                    weight_loaded = True
                    print(f"  ✅ WholeBrainCheckpoint 加载成功")
                    print(f"     step={self.replay.current_step}, loss={meta.get('loss','?')}, "
                          f"phase={meta.get('phase','?')}, format={meta.get('format','?')}")
                    report["weights"]["source"] = "whole_brain_checkpoint"
                    report["weights"]["steps"] = self.replay.current_step
                    report["weights"]["format"] = meta.get("format", "safetensors")
                    report["weights"]["phase"] = meta.get("phase")
            except Exception as e:  # noqa: BLE001
                handle_init_error("bootstrap_core", e, logger=_logger)
                _logger.debug("WholeBrainCheckpoint 跳过: %s", e)

        # B3: WeightRegistry — 降级路径（兼容旧 safetensors）────
        if not weight_loaded and not getattr(self, '_lazy_weights_pending', False):
            try:
                from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
                wr = WeightRegistry()
                wr.load()
                if wr.has_weights('self.assembling.model'):
                    sd = wr.load_model_weights('self.assembling.model', verify_hash=True)
                    if sd is not None:
                        self.model.load_state_dict(sd, strict=False)
                        meta = wr.get_weight_meta('self.assembling.model')
                        if meta and meta.get('step'):
                            self.replay.current_step = int(meta['step'])
                        print(f"  ✅ StorageLayer 权重加载成功 (safetensors降级)")
                        print(f"     step={self.replay.current_step}, tensors={len(sd)}")
                        report["weights"]["source"] = "storage_layer_fallback"
                        weight_loaded = True
            except Exception as e:  # noqa: BLE001
                handle_init_error("bootstrap_core", e, logger=_logger)
                _logger.debug("WeightRegistry 跳过: %s", e)

        if not weight_loaded and not getattr(self, '_lazy_weights_pending', False):
            seed = from_seed or self.replay.get_seed() or random.randint(0, 2**31 - 1)
            self.replay.init_seed(seed, {"d_model": specs["d_model"], "vocab": specs["vocab_size"]})
            log_exists = self.replay.load_log()
            if log_exists and self.replay.current_step > 0:
                print(f"  📜 训练日志: {self.replay.current_step}步 — 需要重放恢复")
                self._replay_weights_from_log()
                report["weights"]["source"] = "log_replay"
                report["weights"]["steps"] = self.replay.current_step
            else:
                print(f"  🌱 冷启动 (seed={seed}) — 随机初始化权重")
                report["weights"]["source"] = "seed_cold"
                report["weights"]["seed"] = seed

        print("\n  ── 权重叠加管道 ──")
        self.stack = WeightStackPipeline(self.model, self.replay)
        self.stack.capture_baseline()
        print(f"  基线层数: {len(self.stack._baseline_shapes)}")

        # [P895-c/P1006] 全脑装配前内存护栏：进程级训练预算判据（替换原整机 used% 口径）。
        # 两条独立语义：(a) 整机可用 < hard_floor → 防 OOM 拒；
        #               (b) 预计进程 WS > total×ratio → 规则W 拒。
        # 配置化开关 assembly_budget.process_budget.enabled=false 时零回退旧口径。
        print("\n  ── 全脑模型装配（魂魄架构）──")
        self._p895c_memory_blocked = False
        try:
            from whole_brain.interfaces.brain_soul import BrainSoul
            # [P907§十三] delta 配置化：awaken_in_phases=true→0.16；false→0.10。
            try:
                from common.L1_0_definitions.constants.path_constants import config_get
                _awaken_in_phases = bool(config_get(
                    "whole_brain", "awaken_in_phases", default=True))
                if _awaken_in_phases:
                    _P895C_AWAKEN_DELTA = float(config_get(
                        "whole_brain", "awaken_full_delta_pct", default=0.16))
                else:
                    _P895C_AWAKEN_DELTA = float(config_get(
                        "whole_brain", "assembly_delta_pct", default=0.10))
            except Exception as e:  # noqa: BLE001
                handle_init_error("bootstrap_core", e, logger=_logger)
                _P895C_AWAKEN_DELTA = 0.16  # 配置不可读走历史保守值
            _p895c_already_awake = (
                getattr(self, '_brain_soul', None) is not None
                and getattr(self._brain_soul, '_awake', False)
            )
            # [P1006] 调用进程级预算判据（模块内部处理 already_awake→delta=0）
            from common.L5_0_core.process_budget import evaluate as _pb_evaluate
            _pb_pre = _pb_evaluate(phase="pre",
                                   delta_pct=_P895C_AWAKEN_DELTA,
                                   already_awake=_p895c_already_awake)
            _p895c_skip = not _pb_pre["allow"]
            _p895c_skip_reason = _pb_pre["reason"]
            if _p895c_skip:
                print(f"  ⚠ [P895-c] 装配前内存判据触发：{_p895c_skip_reason}，"
                      f"跳过全脑装配（降级为独立组件模式）")
                _logger.warning("P895-c 护栏: 装配前判据 %s，跳过全脑装配", _p895c_skip_reason)
                self._brain_soul = None
                self._whole_brain = None
                self._model_bridge = None
                report["whole_brain"] = {"awake": False,
                                         "error": _p895c_skip_reason or "p895c_pre_gate",
                                         "process_budget": _pb_pre}
                awake_ok = False  # [P907 修复] 跳过分支明确赋值，防 UnboundLocalError
            else:
                self._brain_soul = BrainSoul()
                awake_ok = self._brain_soul.awaken(
                    hw_profile=self.hardware,
                    config={},
                    mode=mode,
                )
                # [P1006] 装配后护栏：进程级预算复查（delta=0，已觉醒单例）。
                try:
                    _pb_post = _pb_evaluate(phase="post", delta_pct=0.0,
                                            already_awake=True)
                    if not _pb_post["allow"]:
                        print(f"  ⚠ [P895-c] 装配完成后内存判据触发：{_pb_post['reason']}，"
                              f"拒绝继续（裁剪后峰值仍不够，须回炉）")
                        _logger.warning("P895-c 护栏: 装配后判据 %s，拒绝继续",
                                        _pb_post["reason"])
                        # [P895-c 强化] 设阻塞标志，后续内存敏感阶段入口检查跳过
                        self._p895c_memory_blocked = True
                        self._brain_soul = None
                        self._whole_brain = None
                        self._model_bridge = None
                        report["whole_brain"] = {"awake": False,
                                                 "error": _pb_post["reason"],
                                                 "process_budget": _pb_post}
                        awake_ok = False
                except Exception as e:  # noqa: BLE001
                    handle_init_error("bootstrap_core", e, logger=_logger)
                    _logger.debug("bootstrap 操作失败: %s", e)  # 内存探测失败不阻断（L8 降级）
            if awake_ok:
                self._whole_brain = self._brain_soul.assembler

                if self.model is not None and self._whole_brain is not None:
                    self._whole_brain.inject_component(
                        region_name="language_system",
                        component_name="self_assembling_model",
                        instance=self.model,
                    )

                region_stats = self._whole_brain.list_regions()
                active_regions = [r for r, s in region_stats.items() if s.get('active')]
                total_components = sum(s.get('total_components', 0) for s in region_stats.values())
                loaded_components = sum(s.get('loaded_components', 0) for s in region_stats.values())

                print(f"  🧠 魂已觉醒: BrainSoul → WB-CCM 全脑认知意识模型")
                print(f"     激活脑区: {len(active_regions)}/{len(region_stats)}")
                print(f"     组件加载: {loaded_components}/{total_components}")
                print(f"     当前模式: {self._whole_brain.current_mode()}")
                print(f"     语言组件: self_assembling_model 已注入（共享实例）")

                report["whole_brain"] = {
                    "awake": True,
                    "mode": self._whole_brain.current_mode(),
                    "active_regions": len(active_regions),
                    "total_regions": len(region_stats),
                    "loaded_components": loaded_components,
                    "total_components": total_components,
                }

                # ── 创建 ModelSystemBridge（系统-模型分离）──
                try:
                    from whole_brain.interfaces.model_system_bridge import WholeBrainModelBridge
                    self._model_bridge = WholeBrainModelBridge(brain_soul=self._brain_soul)
                    bridge_spec = self._model_bridge.get_model_spec()
                    bridge_params = self._model_bridge.count_parameters()
                    print(f"\n  ── 系统-模型桥接器 ──")
                    print(f"    Bridge 已创建: ModelSystemBridge")
                    print(f"    全脑参数: {bridge_params.get('total', 0):,}")
                    print(f"    可训练参数: {bridge_params.get('trainable', 0):,}")
                    print(f"    系统层 → Bridge → BrainSoul → WB-CCM（单向数据流）")
                    report["model_bridge"] = {
                        "created": True,
                        "total_params": bridge_params.get("total", 0),
                        "trainable_params": bridge_params.get("trainable", 0),
                    }
                except Exception as _bridge_e:  # noqa: BLE001
                    handle_init_error("bootstrap_core", _bridge_e, logger=_logger)
                    # P543-包4b: 原 print —— Bridge 创建失败，系统层数据流断开。
                    # 已有 report["model_bridge"] 记账，升级 print→warning。
                    _logger.warning(
                        "[P543] ModelBridge 创建失败 degraded=no_model_bridge impact=system_to_brain_dataflow_broken err=%s",
                        str(_bridge_e)[:200])
                    self._model_bridge = None
                    report["model_bridge"] = {"created": False, "error": str(_bridge_e)}
            else:
                print(f"  ⚠ 魂觉醒失败，降级为独立组件模式")
                self._brain_soul = None
                self._whole_brain = None
                self._model_bridge = None
                report["whole_brain"] = {"awake": False, "error": "awaken_failed"}
        except Exception as _wb_e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _wb_e, logger=_logger)
            print(f"  ⚠ 全脑装配异常: {_wb_e}")
            import traceback as _tb
            _tb.print_exc()
            self._brain_soul = None
            self._whole_brain = None
            self._model_bridge = None
            report["whole_brain"] = {"awake": False, "error": str(_wb_e)}
            _logger.debug("全脑模型装配跳过: %s", _wb_e)

        # ── [P0] wiring_groups 配置驱动初始化（优先执行，为后续组件提供依赖）──
        #   规则定义：configs/model/wiring/wiring_groups.yaml § bootstrap_* (priority 1-13)
        #   适配器：  common.L2_0_tools.connectors.bootstrap_adapter
        #   初始化顺序: Hilbert(P10) → BrainFluid(P11) → CognitiveMatrixCore(P12) → WorkingMemory(P13)
        #               → VisionEncoder(P14) → AudioEncoder(P15) → TouchEncoder(P16) → ...
        self._extension_modules = {}
        # [P895-c 强化] 护栏已触发（装配后 >65%）→ 跳过后续内存敏感装配阶段，防内存耗尽
        if getattr(self, '_p895c_memory_blocked', False):
            print(f"  ⚠ [P895-c] 装配已越红线，跳过接线编排/自动接入/权重叠加等后续装配阶段")
            _logger.warning("P895-c: 内存阻塞标志已设，跳过 wiring/自动接入")
            self._call_orchestrator = None
        else:
            _wiring_adapter = BootstrapWiringAdapter(bootstrap_orchestrator=self)
            _wiring_result = _wiring_adapter.wire_all()
            print(f"  📡 接线编排: {_wiring_result['ok_count']}/{_wiring_result['ok_count'] + _wiring_result['fail_count']} 组件已通过配置驱动初始化")

        # ── 显式同步：将 bootstrap 直接属性中的 nn.Module 组件统一注册到 _extension_modules ──
        #   系统归系统（bootstrap管理生命周期），模型归模型（_extension_modules统一注册表）
        #   必须在扫描器之前执行，否则扫描器会误报"注册缺失"
        #   skip_init 工厂模块已在 _register_post_init_to_extension 中注册
        #   此处处理非 skip_init 但通过 _set_on_bootstrap 设置为直接属性的 nn.Module 组件
        try:
            from common.L2_0_tools.connectors.bootstrap_adapter import _sync_direct_attrs_to_extension
            _registered_count = _sync_direct_attrs_to_extension(self)
            if _registered_count > 0:
                print(f"  🔗 显式同步: {_registered_count} 个 nn.Module 组件已注册到 _extension_modules")
        except Exception as _sync_e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _sync_e, logger=_logger)
            _logger.debug("显式同步失败: %s", _sync_e)

        # ── [P0] 启动配置动态扫描 — 在属性同步之后执行，确保能看到所有已注册组件 ──
        try:
            from common.L2_0_tools.startup_config_scanner import StartupConfigScanner
            _scanner = StartupConfigScanner(orchestrator_ref=self, project_root=str(PROJECT_ROOT))
            _scan_report = _scanner.scan_all(auto_fix=True)
            if _scan_report.get('fixes', 0) > 0:
                print(f"  🔧 动态扫描: 自动修复 {_scan_report['fixes']} 个问题")
            if _scan_report.get('errors', 0) == 0 and _scan_report.get('warnings', 0) == 0:
                print(f"  ✅ 动态扫描: 注册·编排·接线·调用闭环验证通过")
        except Exception as _scan_e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _scan_e, logger=_logger)
            print(f"  ⚠ 动态扫描初始化失败: {_scan_e}")

        # ── [P0] 模块自动发现与接入 — 含 _tiandao_meta 的模块零配置自动接入 ──
        #   扫描 src/ 下所有含 _tiandao_meta 类属性的模块
        #   自动生成 wiring_rules / call_specs / cognitive_matrix_assembly 配置
        #   启动时自动注册到 _extension_modules
        if getattr(self, '_p895c_memory_blocked', False):
            print(f"  ⚠ [P895-c] 已越红线，跳过模块自动接入（55 模块注册）")
            _logger.warning("P895-c: 内存阻塞标志已设，跳过自动接入")
        else:
            try:
                from common.L2_0_tools.module_auto_discovery import AutoRegistrationEngine
                _auto_engine = AutoRegistrationEngine(orchestrator_ref=self, project_root=str(PROJECT_ROOT))
                _auto_report = _auto_engine.run(auto_fix=True)
                if _auto_report.get('discovered', 0) > 0:
                    print(f"  🚀 自动接入: 发现 {_auto_report['discovered']} 个模块 | "
                          f"集成 {_auto_report['integrated']} 个 | "
                          f"注册 {_auto_report['registered']} 个")
            except Exception as _auto_e:  # noqa: BLE001
                handle_init_error("bootstrap_core", _auto_e, logger=_logger)
                print(f"  ⚠ 自动接入初始化失败: {_auto_e}")

        # ── [P0] 运行时调用引擎（配置驱动的模块调用编排）──
        #   解决"只实例化、不调用"的根因，从 call_specs.yaml 读取调用语义
        #   RuntimeCallOrchestrator 通过 _extension_modules 查找所有组件

        self._call_orchestrator = None
        try:
            from common.L2_0_tools.connectors.runtime_orchestrator import RuntimeCallOrchestrator
            _call_specs_path = None
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed_cs = get_config_path("model_wiring_call_specs", required=False)
                if _routed_cs and Path(_routed_cs).exists():
                    _call_specs_path = Path(_routed_cs)
            except Exception as e:  # noqa: BLE001
                handle_init_error("bootstrap_core", e, logger=_logger)
                _logger.debug("bootstrap 操作失败: %s", e)
            for _p in [
                Path(PROJECT_ROOT) / "configs" / "model" / "wiring" / "call_specs.yaml",
                Path(__file__).resolve().parents[9] / "configs" / "model" / "wiring" / "call_specs.yaml",
            ]:
                if _call_specs_path is None and _p.exists():
                    _call_specs_path = _p
                    break
            if _call_specs_path is not None:
                import yaml as _cs_yaml
                with open(_call_specs_path, 'r', encoding='utf-8') as _f:
                    _call_specs_cfg = _cs_yaml.safe_load(_f) or {}
                self._call_orchestrator = RuntimeCallOrchestrator(
                    call_specs_config=_call_specs_cfg,
                    orchestrator_ref=self,
                )
                _n_specs = len(self._call_orchestrator.get_all_module_keys())
                print(f"  🎛️  调用编排: {_n_specs} 个模块注册了运行时调用语义")
            else:
                print("  ⚠ 调用编排: 未找到 call_specs.yaml，跳过")
        except Exception as _e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _e, logger=_logger)
            print(f"  ⚠ 调用编排初始化失败: {_e}")
            self._call_orchestrator = None

        # ── [健康巡检] 周期主动巡检器：编排器建成后实例化，复用其 report sink；
        #    sink 为 None 时由 inspector 按既有逻辑懒构造默认 sink（单一通道）。
        #    全程防御性兜底：巡检器装配失败绝不阻断 bootstrap / 训练主流程。
        self._health_inspector = None
        try:
            from common.L2_0_tools.connectors.health_inspector import (
                HealthInspector, unwrap_inspector_config)
            from common.L3_0_base.config.config_router import load_yaml_config as _hic_load
            _hic_raw = _hic_load("health_inspector", required=False) or {}
            _hic_cfg = unwrap_inspector_config(_hic_raw)
            self._health_inspector = HealthInspector(
                config=_hic_cfg,
                orchestrator=self._call_orchestrator,
            )
            print("  🩺 健康巡检: 巡检器已装配（周期 %s 步）"
                  % _hic_cfg.get("interval_steps", 1))
            # [P1053] 探测延迟/连续失败指标接入健康监测判定（失败不阻断）
            try:
                _hmon = get_health_monitor()
                _hmon.bind_inspector(self._health_inspector)
                _started = _hmon.start_if_enabled()
                print("  🩺 健康巡检: 探测指标已接入 health_rules 判定（采样线程 %s）"
                      % ("已启动" if _started else "未启动/已在运行"))
            except Exception as _bind_e:  # noqa: BLE001
                handle_init_error("bootstrap_core", _bind_e, logger=_logger)
                print(f"  ⚠ 探测指标接入失败（不影响巡检）: {_bind_e}")
        except Exception as _hic_e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _hic_e, logger=_logger)
            print(f"  ⚠ 健康巡检器初始化失败（不阻断主流程）: {_hic_e}")
            self._health_inspector = None

        # [别名衍射] 自动发现并注册遗漏模块
        try:
            from common.L1_0_definitions.config.integrator import ConfigIntegrator
            _ci = ConfigIntegrator.get_instance()
            _missing = _ci.auto_register_missing_modules(self)
            if _missing:
                print(f"  🔍 别名衍射: 自动发现 {len(_missing)} 个遗漏模块")

            # [金字塔层级治理] 统计模块层级分布
            _layer_stats = _ci.get_layer_stats()
            _total_mods = sum(s['count'] for s in _layer_stats.values())
            _layer_names = {0: 'L0 adapters', 1: 'L1 definitions', 2: 'L2 toolkit',
                            3: 'L3 foundation', 4: 'L4 engines', 5: 'L5 runtime', 6: 'L6 business'}
            _pyramid_str = ' '.join(f"{_layer_names.get(l, f'L{l}')}={_layer_stats[l]['count']}"
                                    for l in sorted(_layer_stats.keys()))
            print(f"  📐 金字塔架构: {_total_mods} 模块 | {_pyramid_str}")

            # 层级依赖校验
            _violations = _ci.validate_pyramid_dependencies()
            if _violations:
                print(f"  ⚠ 金字塔校验: 发现 {len(_violations)} 处层级违规")
            else:
                print(f"  ✅ 金字塔校验: 依赖关系符合层级规则")
        except Exception as _e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _e, logger=_logger)
            print(f"  ⚠ 别名衍射发现失败: {_e}")

        # [知识图谱加载] 启动时从数据文件加载知识图谱数据
        try:
            _kg = getattr(self, '_extension_modules', {}).get('knowledge_graph')
            if _kg is not None:
                from common.L2_0_tools.knowledge.graph.kg_loader import load_all
                _kg_result = load_all(_kg)
                _triples = _kg_result.get('total_triples', 0)
                _entities = _kg_result.get('entities', 0)
                if _triples > 0:
                    print(f"  📚 知识图谱: {_triples} 三元组, {_entities} 实体")
                else:
                    print(f"  ⚠ 知识图谱: 无数据加载 (检查 data/knowledge/ 目录)")
            else:
                print(f"  ⚠ 知识图谱: 模块未初始化")
        except Exception as _e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _e, logger=_logger)
            print(f"  ⚠ 知识图谱加载失败: {_e}")

        # ── 以下组件已迁移到 wiring_rules.yaml（P0-B4~B10, priority 34-40）──
        #   B4: TrainableConsciousnessBridge (priority 34, post_init: factory_consciousness_bridge)
        #   B5: GenerativeVisionEncoder (priority 35, post_init: factory_vision_model)
        #   B6: EnvironmentSensor (priority 36)
        #   B7: CuriosityEngine (priority 37)
        #   B8: ConfigIntegrator (priority 38, post_init: factory_config_integrator)
        #   B9: FieldEnergyModel (priority 39)
        #   B10: ConceptProjector (priority 40)

        # ── 已迁移到 wiring_groups.yaml 的组件 ──
        #   RealWebFetcher(P1-14) / SNNProcessor(P1-15) / MultimodalIntegration(P1-16)
        #   EmotionModulator(P1-17) / WorldModelFactory(P1-18) / DreamTimeModel(P1-19)
        #   Thalamus(P1-20) / BasalGanglia(P1-21)
        #   wiring 规则优先级: 21-28

        # ── 已迁移到 wiring_groups.yaml 的组件 ──
        #   Hippocampus (P1-07) / Dopamine (P1-08) / Cerebellum (P1-09) / MotorCortex (P1-10)

        # ── [v19] 神经元基础层 / 液态神经元层 / 杏仁核/小脑CMAC/睡眠 ──
        #   已迁移到 wiring_groups.yaml（P0-01~P0-08 + P1-11~P1-13）
        #   wiring 规则优先级: 1-13（LIF/AdaptiveLIF/STDP/Pulse + Liquid4块 + Amygdala/CMAC/Sleep）

        # ── [v19] 记忆桥接运行时执行 ──
        if self.working_memory is not None and self.dual_memory is not None:
            try:
                if hasattr(self.dual_memory, 'bind_working_memory'):
                    self.dual_memory.bind_working_memory(self.working_memory)
                    print(f"  🔗 working_memory → dual_memory 已桥接")
                else:
                    print(f"  ⚠ 工作记忆未桥接（DualMemory 无 bind_working_memory）")
            except Exception as e:  # noqa: BLE001
                handle_init_error("bootstrap_core", e, logger=_logger)
                print(f"  ⚠ 记忆桥接: {e}")

        # B11: DeepTransformerStack 已迁移到 wiring_rules.yaml（priority 41, post_init: factory_deep_transformer）

        total_ext_params = 0
        for name, mod in self._extension_modules.items():
            if mod is not None and hasattr(mod, 'parameters'):
                try:
                    total_ext_params += sum(p.numel() for p in mod.parameters())
                except Exception as e:  # noqa: BLE001
                    handle_init_error("bootstrap_core", e, logger=_logger)
                    # P543-包4b: 原裸吞 pass —— 扩展模块参数量统计失败，
                    # 最终 print 出的 total_ext_params 会偏少。warning 记录模块名。
                    _logger.warning(
                        "[P543] 扩展模块参数量统计失败 degraded=ext_param_count_impacted mod=%s err=%s",
                        name, str(e)[:160])
        print(f"  📊 扩展模块总参数量: {total_ext_params:,}")
        print(f"  ✅ 已激活 {sum(1 for m in self._extension_modules.values() if m is not None)}/{len(self._extension_modules)} 个扩展模块")

        print("\n  ── 自组织系统 ──")
        self.system = SelfOrganizingSystem(hardware=self.hardware, H=self.H)
        self.system.organize()
        topo = self.system.get_topology()
        report["system"] = topo
        print(f"  管道数: {topo['total_pipelines']}")
        for p in topo["pipelines"]:
            print(f"    {p['name']:25s} @{p['hz']}Hz priority={p['priority']}")

        # B12: GodelAgent 已迁移到 wiring_rules.yaml（priority 42, post_init: factory_godel_agent）

        report["hardware"] = {
            "cpu": self.hardware.cpu_cores, "ram_mb": self.hardware.ram_mb,
            "gpu": self.hardware.gpu_type, "npu": self.hardware.npu_available,
            "camera": self.hardware.camera_available, "mic": self.hardware.mic_available,
        }

        # [M1] 多模态传感器采集初始化
        self._sensor_acquisition = None
        self._sensor_pool = None
        try:
            from common.L4_0_engines.hardware.sensors.acquisition.orchestrator import (
                SensorAcquisitionOrchestrator,
            )
            self._sensor_acquisition = SensorAcquisitionOrchestrator(
                camera_fps=5,
                audio_chunk_duration=0.1,
                enable_camera=self.hardware.camera_available,
                enable_microphone=self.hardware.mic_available,
            )
            if self._sensor_acquisition.start():
                self._sensor_pool = self._sensor_acquisition._pool
                print("  ✅ 传感器采集已启动 (camera={}, mic={})".format(
                    self.hardware.camera_available, self.hardware.mic_available))
            else:
                print("  ⚠️ 传感器采集启动失败，训练将降级为纯文本模式")
        except Exception as e:  # noqa: BLE001
            handle_init_error("bootstrap_core", e, logger=_logger)
            _logger.debug("传感器采集初始化跳过: %s", e)
            print("  ⚠️ 传感器采集不可用: {}".format(str(e)[:60]))

        # [P0-2 修复] 初始化 _action_executor — motor_cortex 硬编码调用依赖
        self._action_executor = None
        try:
            from common.L4_1_models.neural.special.motor_cortex import ActionExecutor
            self._action_executor = ActionExecutor()
            print("  ✅ ActionExecutor 已初始化 (motor_cortex 执行器)")
        except Exception as e:  # noqa: BLE001
            handle_init_error("bootstrap_core", e, logger=_logger)
            _logger.debug("ActionExecutor 初始化跳过: %s", e)
            print("  ⚠️ ActionExecutor 不可用: {}".format(str(e)[:60]))

        # [M2 2026-09-12 行动落地硬件] 硬件行动桥（运动命令 → HardwareGateway.control）
        # 配置门控（action_bridge.enabled，默认 false）→ 生产零回归；失败静默降级（L8）。
        self._hardware_bridge = None
        try:
            from common.L0_0_adapters.hardware.gateway.action_bridge import (
                HardwareActionBridge,
            )
            self._hardware_bridge = HardwareActionBridge()
            _hb = "已启用" if self._hardware_bridge.enabled else "默认关"
            print(f"  ✅ 硬件行动桥已初始化 (M2 落地, {_hb})")
            # [P898-续 2026-10-27] MOTOR 模式接线：把硬件行动桥注入 ActionExecutor
            # （桥后建于执行器，此处补挂；MOTOR 命令 → bridge → gateway → ONVIF 云台）
            if self._action_executor is not None:
                try:
                    self._action_executor.hardware_bridge = self._hardware_bridge
                    print("  ✅ ActionExecutor ← 硬件行动桥已注入 (camera_look_* → 云台)")
                    # [P899 2026-10-27] 实例归一：把带桥 ActionExecutor 回注 singleton
                    #   registry，使装配层 compute_rl_reward wrapper 经
                    #   get_preloaded("action_executor") 读到同一实例（同一性断言实证）；
                    #   同时挡住后续 create_instance 懒加载再造第二个无桥裸实例。
                    try:
                        from common.L4_0_engines.system.component_registry import (
                            get_component_registry)
                        _reg = get_component_registry()
                        _info = _reg.get("action_executor")
                        if _info is not None:
                            _info._instance = self._action_executor
                            _info._preload_ok = True
                            print("  ✅ ActionExecutor 已回注 singleton registry "
                                  "(action_executor，MOTOR 奖励反馈通道)")
                        else:
                            print("  ⚠️ registry 无 action_executor 条目，"
                                  "MOTOR 奖励合并将回退纯内部奖励")
                    except Exception as _re:  # noqa: BLE001 — L8
                        _logger.debug("ActionExecutor 回注 registry 跳过: %s", _re)
                except Exception as _e:  # noqa: BLE001 — L8
                    _logger.debug("ActionExecutor 桥注入跳过: %s", _e)
        except Exception as e:  # noqa: BLE001
            handle_init_error("bootstrap_core", e, logger=_logger)
            _logger.debug("硬件行动桥初始化跳过: %s", e)
            print("  ⚠️ 硬件行动桥不可用: {}".format(str(e)[:60]))

        self._initialized = True
        self._auto_quantize()
        self._unified_init_optimizer()

        # [P1-B] WholeBrainTrainingEngine 初始化（L4 引擎层训练入口）
        # B13: 算法侧保留 — 链式调用 load_config→build_optimizer→注入optimizer/scheduler
        #      wiring_rule 声明: bootstrap_training_engine (priority 45, 声明性规则)
        self._training_engine = None
        # [P907 §7.4③] 急切构造后置(P363)：lazy_build=true 装配期不 new/load_config(反量化1.5B=+6GB大头)/build_optimizer，待协调器准入激活懒构造。
        from common.L3_0_base.config.config_router import load_yaml_config as _ly
        _lazy = bool(((_ly("unified_training") or {}).get("training_admission", {}) or {}).get("lazy_build", True))
        if _lazy:
            print("  ⏭ [P907] 急切构造后置(lazy_build=true)，不反量化标准语言，待协调器激活懒构造")
        else:
          try:
            from common.L4_0_engines.training.whole_brain.training_engine import (
                WholeBrainTrainingEngine,
            )
            self._training_engine = WholeBrainTrainingEngine(
                orchestrator=self, device=self.hardware.gpu_type or "cpu"
            )
            if self._training_engine.load_config(config=self._yaml_config):
                trained = self._training_engine.build_optimizer(config=self._yaml_config)
                if trained:
                    self.optimizer = self._training_engine.optimizer
                    self.scheduler = self._training_engine.scheduler

                    # 注入认知权重世代堆栈（如果 wiring 已初始化）
                    if hasattr(self, '_cognitive_stack') and self._cognitive_stack is not None:
                        self._training_engine._generational_stack = self._cognitive_stack
                    if hasattr(self, '_generational_loss') and self._generational_loss is not None:
                        self._training_engine._generational_loss = self._generational_loss

                    print(f"  🧠 WholeBrainTrainingEngine: "
                          f"相位={self._training_engine.current_phase}, "
                          f"优化器=AdamW")
          except Exception as e:  # noqa: BLE001
            handle_init_error("bootstrap_core", e, logger=_logger)
            import traceback as _tb, os as _os
            print(f"  ⚠ WholeBrainTrainingEngine 初始化跳过: {e}")
            _trace_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..", "tmp", "training_engine_trace.txt")
            with open(_trace_path, "w", encoding="utf-8") as _f:
                _f.write(_tb.format_exc())

        # [P348] 配置化训练流程引擎初始化
        self._workflow_engine = None
        try:
            from common.L4_0_engines.training.workflow.engine import TrainingWorkflowEngine
            from common.L4_0_engines.training.workflow.context import TrainingContext
            from common.L4_0_engines.training.workflow.steps import init_check as _p348_init_check
            from common.L4_0_engines.training.workflow.steps import phase_selector as _p348_phase_selector
            from common.L4_0_engines.training.workflow.steps import frequency_controller as _p348_frequency_controller
            from common.L4_0_engines.training.workflow.steps import text_preprocessor as _p348_text_preprocessor
            from common.L4_0_engines.training.workflow.steps import multimodal_acquirer as _p348_multimodal_acquirer
            from common.L4_0_engines.training.workflow.steps import core_forward as _p348_core_forward
            from common.L4_0_engines.training.workflow.steps import deep_transformer_forward as _p348_deep_transformer_forward
            from common.L4_0_engines.training.workflow.steps import loss_computer as _p348_loss_computer
            from common.L4_0_engines.training.workflow.steps import backward_executor as _p348_backward_executor
            from common.L4_0_engines.training.workflow.steps import post_processor as _p348_post_processor
            from common.L4_0_engines.training.workflow.steps import system_data_collector as _p349_system_data_collector

            self._workflow_engine = TrainingWorkflowEngine()
            self._workflow_engine.load_workflow("language_understanding")
            print(f"  📋 P348 WorkflowEngine: {len(self._workflow_engine.steps)} 个步骤已加载")
        except Exception as e:  # noqa: BLE001
            handle_init_error("bootstrap_core", e, logger=_logger)
            print(f"  ⚠ P348 WorkflowEngine 初始化跳过: {e}")

        # [总参数量统计] 汇总 model + extension_modules 中的可训练参数
        try:
            total_params = 0
            if self.model is not None:
                total_params += sum(p.numel() for p in self.model.parameters())
            ext = getattr(self, '_extension_modules', {})
            for _name, _mod in ext.items():
                if hasattr(_mod, 'parameters'):
                    try:
                        _p_count = sum(p.numel() for p in _mod.parameters())
                        if _p_count > 0:
                            total_params += _p_count
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("bootstrap_core", e, logger=_logger)
                        # P543-包4b: 原裸吞 pass —— 总参数量统计漏算该扩展模块。
                        _logger.warning(
                            "[P543] 总参数量统计漏算扩展模块 degraded=total_param_undercount mod=%s err=%s",
                            _name, str(e)[:160])
            self._total_params = total_params
            report["total_params"] = total_params
        except Exception as _e:  # noqa: BLE001
            handle_init_error("bootstrap_core", _e, logger=_logger)
            _logger.debug("总参数量统计失败: %s", _e)

        return report

    def _ensure_lazy_weights(self) -> bool:
        """[P897 懒加载] 训练/推理首次按需加载权重（切片按需加载理念）。

        启动为懒加载模式（seed_model.lazy=true）时，bootstrap 不加载任何权重；
        首次训练/推理前调用本方法按需加载：种子注入 → 检查点 → 冷启动兜底。
        返回 True 表示权重已就绪；非懒加载模式直接返回 True（启动时已加载）。
        """
        if not getattr(self, '_lazy_weights_pending', False):
            return True  # 非懒加载模式，启动时已加载权重
        import random
        _logger.info("P897 lazy: 首次按需加载权重开始")
        # ① 种子注入（对齐 bootstrap 权重初始化 B1 单模型注入路径）
        try:
            from common.L2_0_tools.seeds.pretrained_inject import (
                inject_pretrained_weights, scan_pretrained_models,
            )
            from common.L3_0_base.config.config_router import load_yaml_config
            _train_cfg = load_yaml_config(
                "services_training_unified_unified_training", required=False) or {}
            _seed_cfg = _train_cfg.get("seed_model", {})
            _max_tensors = _seed_cfg.get("max_tensors", 0)
            _search_paths = []
            for _sp in _seed_cfg.get("search_paths", ["."]):
                _p = Path(_sp)
                if not _p.is_absolute():
                    _p = PROJECT_ROOT / _sp
                _search_paths.append(str(_p.resolve()))
            _models = scan_pretrained_models(_search_paths, model=self.model)
            if _models:
                _best = _models[0]
                _result = inject_pretrained_weights(
                    self.model, _best["path"],
                    format_hint=_best["format"],
                    max_tensors=_max_tensors,
                    enable_adaptation=True,
                )
                if _result["success"]:
                    print(f"  🌱 [P897 lazy] 种子按需注入: "
                          f"{_result['loaded_count']}/{_result['tensor_count']} 张量")
                    self._lazy_weights_pending = False
                    return True
                _logger.debug("P897 lazy 种子注入未生效: %s", _result.get("error", "unknown"))
        except Exception as _e:
            _logger.debug("P897 lazy 种子注入失败: %s", _e)
        # ② 检查点兜底（对齐 B2 WholeBrainCheckpoint）
        try:
            from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import \
                WholeBrainCheckpoint
            wbc = WholeBrainCheckpoint(
                checkpoint_dir=str(PROJECT_ROOT / "data" / "checkpoints"),
                max_checkpoints=5,
            )
            state = wbc.load_latest()
            if state is not None:
                self.model.load_state_dict(state["model_sd"], strict=False)
                wbc.restore_model(
                    self.model,
                    extensions=getattr(self, '_extension_modules', None),
                )
                self.replay.current_step = int(state["meta"].get("step", 0))
                print(f"  ✅ [P897 lazy] 检查点按需加载成功 step={self.replay.current_step}")
                self._lazy_weights_pending = False
                return True
        except Exception as _e:
            _logger.debug("P897 lazy 检查点加载失败: %s", _e)
        # ③ 冷启动兜底（随机初始化，训练引擎后续正常推进）
        print("  🌱 [P897 lazy] 无种子/检查点，冷启动随机初始化权重")
        self._lazy_weights_pending = False
        return True
