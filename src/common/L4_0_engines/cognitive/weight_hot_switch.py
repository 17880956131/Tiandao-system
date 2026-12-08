# -*- coding: utf-8 -*-
"""
权重世代热切换 — Phase 10-补丁24-热切换（衔接压缩迭代链路与热更新理念）

用户实锤（2026-08-05 概念对照）：压缩迭代链路（世代/量化/分片/回注）与热更新
机制（文件变更→自动生效）"各管一段、文件交接"，缺一环——"新世代落盘 →
热更新监测 → 推理自动切换到最新世代/统筹态"。本模块补上这一环。

设计（复用不重造）：
  - 版本监测：对每个源（checkpoint / generation / intelligent_core）计算
    "版本指纹"（文件存在性 + 世代数 + 最大世代号 + mtime），指纹变化即新版本
    ——复用 HotReloadManager 的 hash/mtime 检测思路，但独立节流轮询不依赖其启停
  - 加载分派：按源委托既有加载器（复用不重造）——
      checkpoint       → LanguageCheckpoint.load_language_weights（77 键完整权重）
      generation       → TrainingGenerationStack.reconstruct_weights（baseline+Σdelta）
      intelligent_core → CognitiveWeightStack.load_from_disk(...).latest().weights
  - 生效方式：就地 copy_ 到运行中的推理单例（bridge._four_head / core / 全局态）
    ——不重启进程、不新建实例，下一次推理即用新权重（热生效）
  - L8：任一源不可用/加载失败 → warning + 记录，保留旧权重，不 crash
  - L13：get_activation_report 报告切换状态/来源/版本/统计
  - 配置驱动：configs/common/weights/weight_hot_switch.yaml（enabled/check_interval_s/sources/paths）

补丁方法论：本文件为新补丁模块；原文件接线 ≤5 行（e2e_language_bridge.py
generate_with_intent 开头懒加载 check_and_switch，推理时热生效）。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import glob
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L4_0_engines.cognitive.brain_region_expert_mixin import (
    BrainRegionExpertMixin,
)

logger = logging.getLogger("WeightHotSwitcher")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
# P327：路径集中在 config_router.py 路由表，此处仅作路由不可用时的降级值
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "weights",
                                    "weight_hot_switch.yaml")

# 各源缺省路径（相对项目根，配置可覆写）
_DEFAULT_PATHS = {
    "checkpoint": "data/checkpoints/language_bridge.pt",
    "generation": "data/cache/generations",
    "intelligent_core": path_canon.canonicalize(
        "data/weights/intelligent_core/train_loop"),
}


def _load_config() -> Dict[str, Any]:
    # P327: 通过配置路由加载，不再硬编码路径
    config_path = _DEFAULT_CONFIG_PATH  # 默认用原来的路径
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("weight_hot_switch", required=False)
        if routed:
            config_path = routed  # 路由成功就用路由的
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)

    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("weight_hot_switch", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("权重热切换配置加载失败（用缺省）: %s", e)
    return {}


class WeightHotSwitcher(BrainRegionExpertMixin, BaseSingleton):
    """权重世代热切换（单例）— 训练/压缩产物落盘 → 推理实例自动热生效

    [P164] 训练模式保护：当全局训练模式激活时，禁用inplace权重热切换，
    避免 .data.copy_() 操作破坏梯度计算图。
    """

    # [P164] 全局训练模式标志（由UnifiedPipelineEngine.enable_training_mode()设置）
    _training_mode_active: bool = False

    @classmethod
    def set_training_mode(cls, enabled: bool) -> None:
        """[P164] 设置全局训练模式（训练时禁用inplace热切换）

        训练模式下直接禁用整个WeightHotSwitcher实例（ok=False），
        避免所有_apply_*方法中的.data.copy_()操作破坏梯度计算图。
        """
        cls._training_mode_active = enabled
        try:
            inst = cls.get_instance()
            if enabled:
                inst._original_ok = inst.ok
                inst.ok = False
                inst.failed_reason = "P164训练模式保护（禁用inplace权重热切换）"
                logger.debug("[P164] WeightHotSwitcher: 训练模式已激活，整个实例已禁用")
            else:
                if hasattr(inst, '_original_ok'):
                    inst.ok = inst._original_ok
                    inst.failed_reason = None
                    delattr(inst, '_original_ok')
                logger.debug("[P164] WeightHotSwitcher: 训练模式已退出，实例已恢复")
        except Exception as e:
            logger.warning("set_training_mode 执行失败: %s", e)

    @classmethod
    def is_training_mode(cls) -> bool:
        """[P164] 检查是否处于训练模式"""
        return cls._training_mode_active

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        if not self.enabled:
            self.failed_reason = "weight_hot_switch.enabled=false（L8 降级）"
            logger.warning("权重热切换未启用（配置关闭）")
            return
        try:
            self.check_interval_s = float(cfg.get("check_interval_s", 60))
            self.sources: List[str] = list(cfg.get(
                "sources", ["checkpoint", "generation", "intelligent_core"]))
            paths_cfg = cfg.get("paths", {}) or {}
            self.paths: Dict[str, str] = {
                s: paths_cfg.get(s, _DEFAULT_PATHS.get(s, "")) for s in self.sources
            }
            # [P893] brain_region_experts 源：路径缺省取自身配置的 generations_root
            # （weight_hot_switch.yaml 可覆写 paths.brain_region_experts）
            if "brain_region_experts" in self.sources:
                _bre_cfg_now = self._load_brain_region_config()
                self._bre_config = _bre_cfg_now
                # [P893 R4b] 修复空引用：旧代码调用 self._bre_resolve_root()，
                # 该属性全仓不存在 → AttributeError → _on_init 整体失败 →
                # 热切换 ok=False，check_and_switch 每次都直接返回失败（生产 0 次切换）。
                # 现取自身配置的 generations_root（weight_hot_switch.yaml 仍可覆写）。
                _bre_root_rel = str(_bre_cfg_now.get(
                    "generations_root",
                    "data/weights/generations/orchestrator_unified"))
                try:
                    _bre_root = self._abs_path(_bre_root_rel)
                except Exception as e:  # noqa: BLE001 — L8 取不到绝对路径用相对原值
                    logger.warning("_on_init 执行失败: %s", e)
                    _bre_root = _bre_root_rel
                # 注意：self.paths 已由上一步以 _DEFAULT_PATHS.get(s, "") 建出空值键，
                # setdefault 对"已存在但为空"的键无效 → 直接判空赋值（否则指纹恒 None）。
                if not self.paths.get("brain_region_experts"):
                    self.paths["brain_region_experts"] = _bre_root
            # [P46] 世代迭代叠加加载配置（默认关=最新代替换，零回归）
            blend_cfg = cfg.get("blend", {}) or {}
            self.blend_enabled = bool(blend_cfg.get("enabled", False))
            self.blend_method = str(blend_cfg.get("method", "exponential"))
            self.blend_max_generations = int(blend_cfg.get("max_generations", 5))
            self.blend_alpha_decay = float(blend_cfg.get("alpha_decay", 0.5))
            # [P48-R2] 热切换质量闸门（防训练/实验退化产物进生产）
            qg = cfg.get("quality_gate", {}) or {}
            self.qg_enabled = bool(qg.get("enabled", True))
            self.qg_probe_texts = list(qg.get(
                "probe_texts", ["你好，今天天气怎么样？",
                                "小明是一名程序员，他每天写代码。"]))
            self.qg_max_probe_len = int(qg.get("max_probe_len", 24))
            # 探针采样参数 = 生产推理 generate_with_intent 同参数（temp=0.7/top_k=20/rep=1.2）
            # 实机实证：贪心解码（top_k=1）会让基线权重退化为全标点，探针必须用生产参数
            self.qg_probe_temperature = float(qg.get("probe_temperature", 0.7))
            self.qg_probe_top_k = int(qg.get("probe_top_k", 20))
            self.qg_probe_repetition_penalty = float(qg.get(
                "probe_repetition_penalty", 1.2))
            # CJK/长度：报告型指标，>0 才参与硬拒（当前基线质量低，硬拒会误杀）
            self.qg_min_cjk_ratio = float(qg.get("min_cjk_ratio", 0.0))
            self.qg_min_text_len = int(qg.get("min_text_len", 0))
            self.qg_on_probe_error = str(qg.get("on_probe_error", "reject"))
            # [P450] 探针输出认知偏差/自我催眠监测（默认关=零回归；开启后命中→reject）
            self.qg_enable_bias_check = bool(qg.get("enable_bias_check", False))
            self._quality_stats: Dict[str, Any] = {
                "gate_checks": 0, "passed": 0, "rejected": 0, "probe_errors": 0,
                "bias_hits": 0,
            }
        except Exception as e:  # noqa: BLE001 — L8
            self.failed_reason = f"配置解析失败: {e}"
            logger.warning("权重热切换配置解析失败: %s", e)
            return
        self._targets: Optional[Tuple[Any, Any, Any]] = None
        self._last_fingerprint: Dict[str, Any] = {}
        self._last_check: float = 0.0
        self._switch_count: int = 0
        self._current_source: Optional[str] = None
        self._current_version: Any = None
        self._last_switch: Optional[str] = None
        self._errors: Dict[str, str] = {}
        self._call_stats: Dict[str, int] = {
            "check": 0, "switch": 0, "apply_fail": 0, "throttled": 0,
        }
        # [P893] 脑区专家切片配置注入（Mixin 使用；默认关零回归）
        self._bre_config = self._load_brain_region_config()
        self._bre_last_apply: Optional[Dict[str, Any]] = None
        self.ok = True
        logger.info("权重热切换激活: interval=%.0fs sources=%s",
                    self.check_interval_s, self.sources)

    # ── 目标实例注入（缺省懒加载系统单例） ──────────────────────────────

    def set_targets(self, bridge: Any = None, core: Any = None,
                    gs: Any = None) -> None:
        """注入推理实例（bridge._four_head / core / 全局意识态）；None 字段保持缺省"""
        self._targets = (bridge, core, gs)

    def _resolve_targets(self) -> Tuple[Any, Any, Any]:
        if self._targets is not None:
            return self._targets
        bridge = core = gs = None
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import (
                E2ELanguageBridge,
            )
            bridge = E2ELanguageBridge.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 桥实例获取失败(跳过): %s", e)
        try:
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            core = CognitiveMatrixCore()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 矩阵单例获取失败(跳过): %s", e)
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            gs = ConsciousnessRegistry()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 全局意识态获取失败(跳过): %s", e)
        return bridge, core, gs

    # ── [P48-R2] 热切换质量闸门 ──────────────────────────────────────

    def _probe_generate(self, bridge: Any, core: Any, text: str,
                        probe_idx: int = 0) -> str:
        """用当前（候选）权重生成探针文本（低层路径，不触发热切换递归）

        采样参数 = 生产推理 generate_with_intent 同参数（temp=0.7/top_k=20/rep=1.2）：
        闸门必须评估"生产实际会生成的输出"，否则会误判（贪心解码会把基线
        权重退化为全标点，而生产推理并非贪心）。
        固定 seed（torch+random）= 基值 + 探针序号 → 同候选权重评估可复现，
        且不同探针走不同 RNG 流（避免同流采样导致跨输入输出趋同）。
        """
        if core is None or not hasattr(core, "concept_decoder"):
            raise RuntimeError("core 无 concept_decoder")
        if bridge is None or not hasattr(bridge, "_four_head"):
            raise RuntimeError("bridge 无 _four_head")
        bridge._ensure_decoder_protocol(core)
        device = next(bridge._four_head.parameters()).device
        sem_seq = bridge.text_to_token_seq(str(text)[:64], device, core)
        with torch.no_grad():
            # 固定 seed（基值+序号）→ 同候选权重多次评估结果一致（可复现）
            random.seed(20260808 + probe_idx)
            torch.manual_seed(20260808 + probe_idx)
            attn_out, attn_info = bridge._four_head(sem_seq)
            sem_vec = attn_out.mean(dim=1).reshape(-1)
            compact = core.forward(
                visual_feat=sem_vec.unsqueeze(0))["compact"].reshape(-1)
            if compact.dim() == 1:
                compact = compact.unsqueeze(0)
            cond = compact[0].unsqueeze(0)
            gen_kwargs = dict(state_condition=cond,
                              max_len=self.qg_max_probe_len,
                              temperature=self.qg_probe_temperature,
                              top_k=self.qg_probe_top_k,
                              repetition_penalty=self.qg_probe_repetition_penalty)
            if attn_info and attn_info.get("intent_protocol") is not None \
                    and hasattr(core.concept_decoder, "protocol_proj"):
                gen_kwargs["intent_protocol"] = attn_info["intent_protocol"]
                # 与生产路径一致：协议注入强度随采样温度
                gen_kwargs["protocol_temperature"] = self.qg_probe_temperature
            token_ids, _ = core.concept_decoder.generate(**gen_kwargs)
        return str(core._decode_tokens_to_text(token_ids) or "")

    def _quality_check(self, bridge: Any, core: Any) -> Tuple[bool, Dict[str, Any]]:
        """质量闸门：生成探针文本，校验 非空/CJK 比例/长度/跨输入多样性

        Returns:
            (passed, metrics)
        """
        self._quality_stats["gate_checks"] += 1
        metrics: Dict[str, Any] = {"probes": {}}
        outputs: List[str] = []
        try:
            for i, probe in enumerate(self.qg_probe_texts[:3]):
                out = self._probe_generate(bridge, core, probe, probe_idx=i)
                outputs.append(out)
                metrics["probes"][f"probe_{i}"] = {
                    "input": probe[:20], "output": out[:40],
                    "len": len(out),
                    "cjk_ratio": round(self._cjk_ratio(out), 4),
                }
        except Exception as e:  # noqa: BLE001 — L8
            self._quality_stats["probe_errors"] += 1
            metrics["probe_error"] = f"{type(e).__name__}: {str(e)[:80]}"
            if self.qg_on_probe_error == "allow":
                metrics["decision"] = "allow_on_error"
                self._quality_stats["passed"] += 1
                return True, metrics
            metrics["decision"] = "reject_on_error"
            self._quality_stats["rejected"] += 1
            return False, metrics
        # 判据（退化检测，非质量打分）——实机实证标定（2026-08-08）：
        #  P48 60步污染产物：三条输入全输出固定"感知样本"（distinct=1）
        #  基线 p55 真实推理：输出含 '，' / '' / '，，。和，'（跨输入有区分）
        # → 核心判据 = 跨输入区分度（固定复读/标点退化 distinct=1 被拒）：
        #  1. 实质（非空）输出 ≥2 条（排除崩溃/空输出）
        #  2. 非空输出跨输入区分度 ≥2（排除固定短句复读、全标点退化）
        #  CJK 比例/文本长度 = 报告型指标；配置阈值 >0 时参与硬拒
        #   （当前基线 avg_cjk≈0.07/长度 0-5，阈值硬拒会误杀基线 → 默认 0=仅报告）
        reasons = []
        non_empty = [o for o in outputs if o]
        if len(non_empty) < 2:
            reasons.append("实质输出不足2条（空/崩溃）")
        if len(set(non_empty)) < 2:
            reasons.append("跨输入无区分（固定复读/标点退化）")
        cjk_vals = [self._cjk_ratio(o) for o in outputs]
        avg_cjk = (sum(cjk_vals) / len(cjk_vals)) if cjk_vals else 0.0
        if self.qg_min_cjk_ratio > 0 and avg_cjk < self.qg_min_cjk_ratio:
            reasons.append(f"平均CJK低 {avg_cjk:.3f}<{self.qg_min_cjk_ratio}")
        long_enough = [o for o in outputs if len(o) >= self.qg_min_text_len]
        if self.qg_min_text_len > 0 and len(long_enough) < 2:
            reasons.append(f"实质长度输出不足2个(<{self.qg_min_text_len})")
        metrics["reasons"] = reasons
        metrics["avg_cjk_ratio"] = round(avg_cjk, 4)
        metrics["distinct_outputs"] = len(set(outputs))
        metrics["distinct_non_empty"] = len(set(non_empty))
        metrics["outputs_snapshot"] = [o[:30] for o in outputs]
        # [P450] 认知偏差/自我催眠监测（默认关=零回归；开启后命中→reject 走回滚）
        if self.qg_enable_bias_check:
            self._bias_check_outputs(outputs, reasons, metrics)
        if reasons:
            metrics["decision"] = "reject"
            self._quality_stats["rejected"] += 1
            return False, metrics
        metrics["decision"] = "pass"
        self._quality_stats["passed"] += 1
        return True, metrics

    @staticmethod
    def _cjk_ratio(text: str) -> float:
        if not text:
            return 0.0
        hits = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return hits / max(1, len(text))

    def _bias_check_outputs(self, outputs: List[str], reasons: List[str],
                            metrics: Dict[str, Any]) -> None:
        """[P450] 探针输出认知偏差/自我催眠监测（P1 接入）。

        默认关（qg_enable_bias_check=False）零回归；开启后对探针生成文本做
        认知偏差/自我催眠判定，命中 → 追加 reason → 走既有回滚路径（L8 自护：
        CognitiveBiasMonitor 不可用不阻断，仅记录）。
        """
        try:
            from common.L3_0_base.base.monitor.variants.cognitive_bias_monitor import (
                CognitiveBiasMonitor)
            probe = CognitiveBiasMonitor.get_instance()
            bias_reasons: List[str] = []
            for out in outputs:
                if not out:
                    continue
                ev = probe.monitor(text=out)
                if ev["detected"]:
                    bias_reasons.append(f"{ev['issue']}(sev={ev['severity']})")
            metrics["bias_check"] = {
                "enabled": True,
                "hit_count": len(bias_reasons),
                "hits": bias_reasons[:5],
            }
            if bias_reasons:
                self._quality_stats["bias_hits"] += len(bias_reasons)
                reasons.append("认知偏差/自我催眠:" + "；".join(bias_reasons[:2]))
        except Exception as e:  # noqa: BLE001 — L8 自护
            metrics["bias_check"] = {"enabled": True,
                                     "error": f"{type(e).__name__}"}
            logger.warning("权重热切换: 认知偏差监测跳过: %s", e)

    def _snapshot_targets(self, bridge: Any, core: Any,
                          gs: Any) -> Optional[Dict[str, Any]]:
        """保存当前推理实例权重快照（质量闸门回滚用）"""
        import copy
        snap: Dict[str, Any] = {}
        try:
            if bridge is not None and hasattr(bridge, "_four_head"):
                snap["four_head"] = copy.deepcopy(
                    {k: v.detach().clone() for k, v in
                     bridge._four_head.state_dict().items()})
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 快照四头失败(跳过): %s", e)
        try:
            if core is not None:
                snap["core"] = copy.deepcopy(
                    {k: v.detach().clone() for k, v in core.state_dict().items()})
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 快照矩阵失败(跳过): %s", e)
        try:
            if gs is not None and hasattr(gs, "_state_vec_param"):
                snap["gs"] = {
                    "state_vec": gs._state_vec_param.detach().clone(),
                }
                if hasattr(gs, "_hamiltonian_param"):
                    snap["gs"]["hamiltonian"] = \
                        gs._hamiltonian_param.detach().clone()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 快照全局态失败(跳过): %s", e)
        return snap

    def _restore_targets(self, snapshot: Optional[Dict[str, Any]],
                         bridge: Any, core: Any, gs: Any) -> None:
        """质量闸门拒绝后回滚到快照权重（L8：恢复失败仅 warning）"""
        if not snapshot:
            return
        try:
            if "four_head" in snapshot and bridge is not None \
                    and hasattr(bridge, "_four_head"):
                bridge._four_head.load_state_dict(snapshot["four_head"], strict=False)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 回滚四头失败(跳过): %s", e)
        try:
            if "core" in snapshot and core is not None:
                core.load_state_dict(snapshot["core"], strict=False)
                # [P1038-S30] 回滚恢复旧权重后同样失效前缀状态缓存
                try:
                    from common.L2_0_tools.concept_prefix_state_cache import (
                        invalidate_prefix_cache)
                    invalidate_prefix_cache(
                        getattr(core, "concept_decoder", None))
                except Exception as e:  # noqa: BLE001 — 失效失败不阻断回滚
                    logger.error("_restore_targets 执行失败: %s", e)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 回滚矩阵失败(跳过): %s", e)
        try:
            if "gs" in snapshot and gs is not None:
                gsd = snapshot["gs"]
                if "state_vec" in gsd and hasattr(gs, "_state_vec_param"):
                    gs._state_vec_param.data.copy_(gsd["state_vec"])
                if "hamiltonian" in gsd and hasattr(gs, "_hamiltonian_param"):
                    gs._hamiltonian_param.data.copy_(gsd["hamiltonian"])
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换: 回滚全局态失败(跳过): %s", e)

    # ── 版本指纹（文件系统监测） ────────────────────────────────────────

    def _abs_path(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(_PROJECT_ROOT, path)

    def _source_fingerprint(self, source: str) -> Optional[Tuple]:
        """计算源版本指纹；源不可用（缺失/为空）返回 None"""
        path = self.paths.get(source, "")
        if not path and source == "third_party_delta":
            # [P915 Phase C] delta 路径在 third_party_delta.yaml hot_switch.path
            try:
                from common.L3_0_base.config.config_router import (
                    load_yaml_config)
                path = (load_yaml_config("third_party_delta").get(
                    "hot_switch", {}) or {}).get("path", "")
            except Exception as e:  # noqa: BLE001
                logger.warning("_source_fingerprint 执行失败: %s", e)
                path = ""
        if not path:
            return None
        p = self._abs_path(path)
        if source == "checkpoint":
            if not os.path.exists(p):
                return None
            st = os.stat(p)
            return ("ckpt", round(st.st_mtime, 3), st.st_size)
        # generation / intelligent_core：目录内世代文件
        if not os.path.isdir(p):
            return None
        if source == "generation":
            files = sorted(glob.glob(os.path.join(p, "gen_*.pt")))
        elif source == "brain_region_experts":
            # [P893] orchestrator_unified 世代目录（gen_*_full/，manifest 真源）
            return self._bre_source_fingerprint(p)
        else:
            files = sorted(glob.glob(os.path.join(p, "gen_*.safetensors")))
        if not files:
            return None
        max_gen = 0
        latest_mtime = 0.0
        for f in files:
            base = os.path.basename(f)
            try:
                max_gen = max(max_gen, int(base.split("_")[1]))
            except Exception as e:  # noqa: BLE001 — 非世代命名文件忽略
                logger.warning("_source_fingerprint 执行失败: %s", e)
            latest_mtime = max(latest_mtime, os.stat(f).st_mtime)
        return ("dir", len(files), max_gen, round(latest_mtime, 3))

    # ── 切换分派（复用既有加载器，就地 copy_ 到运行实例） ───────────────

    def _apply(self, source: str, bridge: Any, core: Any,
               gs: Any) -> bool:
        if source == "checkpoint":
            return self._apply_checkpoint(bridge, core, gs)
        if source == "generation":
            return self._apply_generation(bridge, core, gs)
        if source == "intelligent_core":
            return self._apply_intelligent_core(bridge, core)
        if source == "brain_region_experts":
            # [P893] 按脑区专家切片加载（Mixin 提供；默认关零回归）
            return self._apply_brain_region_source(bridge, core, gs)
        if source == "third_party_delta":
            # [P915 Phase C] 第三方 delta 世代叠加态：baseline + α·Δ_proj
            # enabled=false（third_party_delta.yaml）→ 返回 False，零生产启用
            return self._apply_third_party_delta(bridge, core, gs)
        return False

    def _apply_checkpoint(self, bridge: Any, core: Any, gs: Any) -> bool:
        """checkpoint 源：LanguageCheckpoint 完整加载（补丁6 复用）"""
        try:
            from common.L4_0_engines.cognitive.language_checkpoint import (
                LanguageCheckpoint,
            )
            path = self._abs_path(self.paths["checkpoint"])
            return bool(LanguageCheckpoint().load_language_weights(
                path=path, bridge=bridge, core=core, gs=gs))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 checkpoint 加载失败: %s", e)
            return False

    def _apply_generation(self, bridge: Any, core: Any, gs: Any) -> bool:
        """generation 源：世代栈重建（补丁4 复用）

        [P46] blend_enabled=true → 最近 max_generations 代加权融合（世代迭代叠加）；
        false（默认）→ 最新代替换（零回归）。
        """
        try:
            from common.L2_0_tools.modeling.weights.training_generation import (
                TrainingGenerationStack,
            )
            stack = TrainingGenerationStack()
            # [清账 2026-08-10] 世代数判定改磁盘口径：generation_count() 返回
            # 内存栈世代数（跨进程启动为空 → 0），磁盘 48 代被判"无可加载"→
            # generation 源热切换永不生效。disk_generation_count() 为磁盘口径。
            n_total = (stack.disk_generation_count()
                       if hasattr(stack, "disk_generation_count")
                       else stack.generation_count())
            if n_total <= 0:
                logger.warning("权重热切换 generation: 无可加载世代")
                return False
            if not self.blend_enabled:
                # [checkpoint 生命周期治理 2026-08-17] 从最新世代向下逐代尝试：
                # 命中架构不兼容/无可兼容键的世代时跳过并继续尝试更早世代，
                # 不再"找到第一个非空世代即 break"——避免旧架构世代阻塞热切换。
                n_apply = 0
                for gen in range(n_total, 0, -1):
                    weights = stack.reconstruct_weights(gen)
                    if not weights:
                        continue
                    n_apply = self._load_generation_weights(
                        weights, bridge, core, gs)
                    if n_apply > 0:
                        logger.info(
                            "权重热切换 generation: 已加载世代 g%d（%d 键）",
                            gen, n_apply)
                        break
                    logger.warning(
                        "权重热切换 generation: 世代 g%d 无可兼容键，尝试更早世代",
                        gen)
                if n_apply <= 0:
                    logger.warning("权重热切换 generation: 无可加载世代")
                return n_apply > 0
            # [P46] 世代迭代叠加：最近 max_generations 代加权融合
            n_use = self.blend_max_generations or n_total
            n_use = max(1, min(n_use, n_total))
            blended: Dict[str, Any] = {}
            weights_by_gen: Dict[int, Dict[str, Any]] = {}
            for gen in range(n_total - n_use + 1, n_total + 1):
                w = stack.reconstruct_weights(gen)
                if w:
                    weights_by_gen[gen] = w
            if not weights_by_gen:
                return False
            # 融合权重：exponential（越新越大）/ equal（等权）
            for gen, w in weights_by_gen.items():
                if self.blend_method == "equal":
                    alpha = 1.0 / len(weights_by_gen)
                else:  # exponential（默认，越新越重）
                    alpha = self.blend_alpha_decay ** (n_total - gen) \
                        if self.blend_alpha_decay > 0 else 1.0
                for name, param in w.items():
                    p = param.detach().clone() * alpha \
                        if hasattr(param, "detach") else param * alpha
                    blended[name] = blended.get(name, 0.0) + p
            total_alpha = sum(
                (1.0 / len(weights_by_gen) if self.blend_method == "equal"
                 else self.blend_alpha_decay ** (n_total - g))
                for g in weights_by_gen) or 1.0
            for name in blended:
                blended[name] = blended[name] / total_alpha
            n_apply = self._load_generation_weights(blended, bridge, core, gs)
            if n_apply <= 0:
                logger.warning("权重热切换 generation 叠加加载失败(无匹配键)")
            return n_apply > 0
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 generation 加载失败: %s", e)
            return False

    def _load_generation_weights(self, weights: Dict[str, Any],
                                 bridge: Any, core: Any, gs: Any) -> int:
        """世代快照键（four_head.*/matrix.*/gs.*）→ 运行实例，就地 copy_

        [checkpoint 生命周期治理 2026-08-17] 复用 _apply_compatible 形状兼容过滤：
        世代栈中不同架构（维度/键结构）的键跳过并告警，匹配键正常加载（L8 优雅
        降级），不再因单键形状不匹配导致整次 apply 失败。与 _apply_intelligent_core
        路径行为一致。
        """
        n = 0
        try:
            if bridge is not None and hasattr(bridge, "_four_head"):
                sd = {k[len("four_head."):]: v for k, v in weights.items()
                      if k.startswith("four_head.")}
                if sd:
                    n += self._apply_compatible(bridge._four_head, sd,
                                                "generation")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 generation 四头加载失败(跳过): %s", e)
        try:
            if core is not None:
                sd = {k[len("matrix."):]: v for k, v in weights.items()
                      if k.startswith("matrix.")}
                if sd:
                    n += self._apply_compatible(core, sd, "generation")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 generation 矩阵加载失败(跳过): %s", e)
        try:
            if gs is not None:
                gsd = {k[len("gs."):]: v for k, v in weights.items()
                       if k.startswith("gs.")}
                if gsd and hasattr(gs, "_state_vec_param"):
                    # [resume设备迁移修复] gs 全局态子路径原裸 copy_：世代张量经
                    # reconstruct_weights 恒在 cpu，而 gs 参数随 bridge/core 装配在 xpu
                    # → copy_ 跨设备报 "Expected all tensors to be on the same device"，
                    # resume 整次失败回退冷启动（已训世代权重白费）。four_head/matrix 子
                    # 路径已由 _apply_compatible(P526) 统一迁移，唯独 gs 漏迁。照同一模式：
                    # copy_ 前把源张量迁到目标参数所在设备，try/except 兜底 cpu。
                    if "state_vec" in gsd:
                        try:
                            _dev = gs._state_vec_param.device
                        except Exception as e:  # noqa: BLE001 — 兜底 cpu
                            logger.warning("_load_generation_weights 执行失败: %s", e)
                            _dev = torch.device("cpu")
                        _src = gsd["state_vec"]
                        if hasattr(_src, "to") and _src.device != _dev:
                            _src = _src.to(_dev)
                        gs._state_vec_param.data.copy_(_src)
                    if "hamiltonian" in gsd and hasattr(gs, "_hamiltonian_param"):
                        try:
                            _dev = gs._hamiltonian_param.device
                        except Exception as e:  # noqa: BLE001 — 兜底 cpu
                            logger.warning("_load_generation_weights 执行失败: %s", e)
                            _dev = torch.device("cpu")
                        _src = gsd["hamiltonian"]
                        if hasattr(_src, "to") and _src.device != _dev:
                            _src = _src.to(_dev)
                        gs._hamiltonian_param.data.copy_(_src)
                    n += 1
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 generation 全局态加载失败(跳过): %s", e)
        return n

    def _apply_intelligent_core(self, bridge: Any, core: Any) -> bool:
        """intelligent_core 源：压缩智能核（补丁24 复用）

        [P46] blend_enabled=true → CognitiveWeightStack.blend() 多代叠加
        （复用已就绪的 blend 机制，不重造）；false（默认）→ 最新代替换。
        [B1-治理] 形状兼容过滤：压缩产物词表（旧 2048）与当前运行时 core
        词表（BPE 默认 151665）不一致时，跳过不匹配键并告警（L8 优雅降级），
        不再因单键尺寸不匹配导致整次 apply 失败。
        """
        try:
            from common.L2_0_tools.modeling.weights.cognitive_stack import (
                CognitiveWeightStack,
            )
            p = self._abs_path(self.paths["intelligent_core"])
            stack = CognitiveWeightStack.load_from_disk(p)
            if self.blend_enabled:
                weights = stack.blend(self.blend_method)
            else:
                latest = stack.latest()
                weights = latest.weights if latest else {}
            if not weights:
                logger.warning("权重热切换 intelligent_core: 无最新世代")
                return False
            n = 0
            if bridge is not None and hasattr(bridge, "_four_head"):
                sd = {k[len("_four_head."):]: v for k, v in weights.items()
                      if k.startswith("_four_head.")}
                if sd:
                    n += self._apply_compatible(bridge._four_head, sd, "intelligent_core")
            if core is not None:
                sd = {k[len("_core."):]: v for k, v in weights.items()
                      if k.startswith("_core.")}
                if sd:
                    n += self._apply_compatible(core, sd, "intelligent_core")
            return n > 0
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 intelligent_core 加载失败: %s", e)
            return False

    def _apply_third_party_delta(self, bridge: Any, core: Any,
                                 gs: Any) -> bool:
        """[P915 Phase C] 第三方 delta 世代叠加态：W_active = W_baseline + α·Δ_dequant。

        配置驱动（configs/common/weights/third_party_delta.yaml hot_switch 段）：
          - enabled=false（默认）→ 直接返回 False，零生产启用（L8 保留旧权重）
          - enabled=true → 先叠 generation 基底（_apply_generation），再加载
            data/weights/third_party_delta/delta_*.npz（int8 dequant），α 叠加。
        delta shards 缺失/不可用 → 返回 False（诚实三态，不编造权重）。
        """
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config)
            hs = (load_yaml_config("third_party_delta").get(
                "hot_switch", {}) or {})
            if not bool(hs.get("enabled", False)):
                # 零生产启用：registered/disabled 态，保留旧权重
                return False
            alpha = float(hs.get("alpha", 0.3))
            delta_path = self._abs_path(hs.get("path", ""))
            if not delta_path or not os.path.isdir(delta_path):
                logger.warning(
                    "权重热切换 third_party_delta: 切片目录缺失 %s（L8 降级）",
                    delta_path)
                return False
            # 1) 先叠 generation 共享基底（baseline reconstruct）
            if not self._apply_generation(bridge, core, gs):
                logger.warning(
                    "权重热切换 third_party_delta: 基底 reconstruct 失败")
                return False
            # 2) 加载 delta 切片（int8 dequant）+ α 叠加
            import numpy as _np
            shards = sorted(glob.glob(
                os.path.join(delta_path, "delta_*.npz")))
            if not shards:
                logger.warning(
                    "权重热切换 third_party_delta: delta_*.npz 无切片")
                return False
            delta_sd: Dict[str, Any] = {}
            for sf in shards:
                z = _np.load(sf, allow_pickle=True)
                for k in z.files:
                    arr = z[k]
                    # int8 对称量化反量化（若存 scale 则反量化，否则原样）
                    if arr.dtype == _np.int8:
                        sk = k + "__scale"
                        sc = float(z[sk]) if sk in z.files else 1.0 / 127.0
                        arr = arr.astype(_np.float32) * sc
                    delta_sd[k] = torch.as_tensor(arr)
            n = 0
            if bridge is not None and hasattr(bridge, "_four_head"):
                sd = {k[len("_four_head."):]: v for k, v in delta_sd.items()
                      if k.startswith("_four_head.")}
                if sd:
                    # α·Δ 叠加到当前基底权重
                    n += self._apply_compatible(
                        bridge._four_head, sd, "third_party_delta",
                        alpha=alpha, additive=True)
            if core is not None:
                sd = {k[len("_core."):]: v for k, v in delta_sd.items()
                      if k.startswith("_core.")}
                if sd:
                    n += self._apply_compatible(
                        core, sd, "third_party_delta",
                        alpha=alpha, additive=True)
            logger.info(
                "权重热切换 third_party_delta: alpha=%.3f shards=%d "
                "keys_applied=%d", alpha, len(shards), n)
            return n > 0
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重热切换 third_party_delta 失败(降级): %r", e)
            return False

    @staticmethod
    def _apply_compatible(module: Any, sd: Dict[str, Any],
                          source: str,
                          alpha: float = 1.0,
                          additive: bool = False) -> int:
        """按形状兼容过滤加载 state_dict（L8 优雅降级）

        词表/架构维度变化时，不匹配键跳过并告警，匹配键正常加载。
        返回成功应用键数；0 = 无兼容键（调用方按失败处理）。
        """
        target = module.state_dict()
        ok: Dict[str, Any] = {}
        skipped: List[str] = []
        # [P526 模型装配消费 2026-10-09] 设备统一迁移（对齐 P487 _project_param 模式）：
        # 世代张量可能 xpu/cpu 混合（训练在 xpu、量化/重建在 cpu）→ load_state_dict
        # 报 "Expected all tensors to be on the same device" 整次失败 → 新世代热切换
        # 永远消费不了（L8 保留旧权重）。入口统一迁到 module 参数所在设备。
        try:
            _dev = next(module.parameters()).device
        except Exception as e:  # noqa: BLE001 — 无参数模块按 cpu 处理
            logger.warning("_apply_compatible 执行失败: %s", e)
            _dev = torch.device("cpu")
        applied = 0
        for k, v in sd.items():
            if k in target and tuple(target[k].shape) == tuple(v.shape):
                if hasattr(v, "to") and v.device != _dev:
                    v = v.to(_dev)
                if additive:
                    # [P915] α·Δ 叠加到当前基底权重（非替换，保留 baseline）
                    with torch.no_grad():
                        target[k].add_(alpha * v)
                    applied += 1
                else:
                    ok[k] = v
            else:
                skipped.append(k)
        if skipped:
            logger.warning(
                "权重热切换 %s: %d 键形状不匹配跳过(维度变化): %s",
                source, len(skipped), skipped[:5])
        if ok:
            module.load_state_dict(ok, strict=False)
        return len(ok) + applied

    # ── 主入口：监测 + 热切换 ──────────────────────────────────────────

    def check_and_switch(self, force: bool = False) -> Dict[str, Any]:
        """懒加载热检查：指纹变化 → 自动切换最新权重到推理实例（不重启）

        [P48-R2] 质量闸门：apply 后生成探针验证候选权重质量；不达标 →
        回滚旧权重（L8 保留旧权重）+ 记录，不切换。enabled=false 零回归。
        force=True 跳过节流；返回状态 dict（checked/switched/...）

        [P164] 训练模式保护：训练模式下直接跳过，避免inplace操作破坏梯度计算图。
        """
        # [P164] 训练模式下禁用热切换（避免.data.copy_()破坏梯度计算图）
        if self.is_training_mode():
            return {"ok": True, "checked": False, "switched": None,
                    "reason": "training_mode_active（P164训练模式保护，跳过inplace热切换）"}
        if not self.ok:
            return {"ok": False, "checked": False, "reason": self.failed_reason}
        now = time.time()
        if not force and now - self._last_check < self.check_interval_s:
            self._call_stats["throttled"] += 1
            return {"ok": True, "checked": False, "reason": "throttled",
                    "interval_s": self.check_interval_s}
        self._last_check = now
        self._call_stats["check"] += 1
        bridge, core, gs = self._resolve_targets()
        switched: Optional[str] = None
        for source in self.sources:
            fp = self._source_fingerprint(source)
            if fp is None:
                continue  # 源不可用（目录/文件缺失）
            prev = self._last_fingerprint.get(source)
            changed = prev is None or fp != prev
            if not changed:
                continue
            self._last_fingerprint[source] = fp
            # [P48-R2] 质量闸门：先保存旧权重快照（apply 前）
            snapshot = None
            if self.qg_enabled:
                snapshot = self._snapshot_targets(bridge, core, gs)
            if self._apply(source, bridge, core, gs):
                # [P48-R2] 质量闸门：apply 后探针验证
                if self.qg_enabled:
                    passed, metrics = self._quality_check(bridge, core)
                    self._quality_stats["last_metrics"] = metrics
                    if not passed:
                        # 回滚旧权重（L8 保留旧权重不 crash）
                        self._restore_targets(snapshot, bridge, core, gs)
                        self._errors[source] = \
                            f"质量闸门拒绝: {metrics.get('reasons') or metrics.get('decision')}"
                        self._call_stats["apply_fail"] += 1
                        logger.warning(
                            "权重热切换: %s 质量闸门拒绝(回滚旧权重) %s",
                            source, metrics.get("reasons"))
                        continue  # 该源不切换，继续下一源
                switched = source
                self._switch_count += 1
                self._call_stats["switch"] += 1
                self._current_source = source
                self._current_version = fp
                self._last_switch = time.strftime("%Y-%m-%d %H:%M:%S")
                logger.info("权重热切换: 已切换到 %s 最新版本 %s",
                            source, fp)
                # [P1038-S30] 权重落地后主动失效前缀状态缓存（旧状态对应旧权重）
                try:
                    from common.L2_0_tools.concept_prefix_state_cache import (
                        invalidate_prefix_cache)
                    invalidate_prefix_cache(
                        getattr(core, "concept_decoder", None))
                except Exception as e:  # noqa: BLE001 — 失效失败不阻断热切换
                    logger.warning("check_and_switch 执行失败: %s", e)
                break  # 高优先源命中即止
            self._errors[source] = f"加载失败 {fp}"
            self._call_stats["apply_fail"] += 1
            logger.warning("权重热切换: %s 应用失败（L8 保留旧权重）", source)
        # [P505 v3] 热更新增量同步装配缓存：切换成功后重写 four_head 区域切片，
        # 下次装配按区域加载只替换该区域（秒级增量，热更新不因装配缓存命中而丢失）。
        if switched is not None:
            self._sync_assembly_cache_region(bridge)
        return {"ok": True, "checked": True, "switched": switched,
                "current_source": self._current_source,
                "current_version": self._current_version,
                "switch_count": self._switch_count,
                "quality_gate": self._quality_stats if self.qg_enabled else None,
                "errors": dict(self._errors)}

    # ── L13 激活报告 ───────────────────────────────────────────────────

    def _sync_assembly_cache_region(self, bridge: Any) -> None:
        """[P505 v3] 热更新增量同步装配缓存：热生效后重写 four_head 区域切片。

        热切换（check_and_switch 就地 copy_ 到 bridge._four_head 等）后调用，
        用热切换后的新权重重写装配缓存 lang_layer_assembly.pt.four_head.pt
        （BF16 + 区域指纹，格式与写缓存 v3 一致）→ 下次装配按区域加载只替换
        four_head 区域，秒级增量；否则装配缓存命中会带回旧权重（热更新丢失）。
        L8：任何失败仅 warning，不影响已生效的热切换。
        """
        try:
            if bridge is None or not hasattr(bridge, "_four_head"):
                return
            # [P1038-R4] 缓存区域同步为热生效后的 best-effort 旁路：单例未构造时 peek 得 None，
            # 跳过本次切片重写（L8 降级），不反量化/不装配训练器；热切换已就地生效在 bridge。
            from whole_brain.training import peek_whole_brain_trainer
            _t = peek_whole_brain_trainer()
            if _t is not None and hasattr(_t, "_write_region_cache"):
                _t._write_region_cache("four_head", bridge._four_head.state_dict())
        except Exception as _hwe:  # noqa: BLE001 — L8
            logger.warning("[P505v3] 热更新装配缓存区域同步失败(不影响热生效): %s", _hwe)

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "WeightHotSwitcher (Phase 10-补丁24-热切换)",
            "ok": self.ok,
            "enabled": self.enabled,
            "check_interval_s": getattr(self, "check_interval_s", 60),
            "sources": list(getattr(self, "sources", [])),
            "paths": dict(getattr(self, "paths", {})),
            "current_source": self._current_source,
            "current_version": self._current_version,
            "last_switch": self._last_switch,
            "switch_count": self._switch_count,
            "errors": dict(getattr(self, "_errors", {})),
            "call_stats": dict(getattr(self, "_call_stats", {})),
            "blend_enabled": getattr(self, "blend_enabled", False),
            "blend_method": getattr(self, "blend_method", "exponential"),
            "blend_max_generations": getattr(self, "blend_max_generations", 5),
            "quality_gate_enabled": getattr(self, "qg_enabled", False),
            "quality_gate_stats": getattr(self, "_quality_stats", {}),
            "failed_reason": self.failed_reason,
        }


def hot_switch_check(bridge: Any = None, core: Any = None,
                     gs: Any = None) -> None:
    """推理懒加载热检查（补丁接线入口，原文件仅 1 行调用）

    - 目标实例缺省自动解析（系统单例）；显式传入且未注入过时按传入注入
    - 内部节流 + L8：任何失败静默降级，不打断推理
    """
    try:
        sw = WeightHotSwitcher()
        if not sw.ok:
            return
        if sw._targets is None and bridge is not None:
            sw.set_targets(bridge=bridge, core=core, gs=gs)
        sw.check_and_switch()
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("权重热切换懒加载检查跳过（L8）: %s", e)


__all__ = ["WeightHotSwitcher", "hot_switch_check"]

