# -*- coding: utf-8 -*-
"""
天道自演化架构 — 训练管道与自组织系统
TrainingLogReplay / WeightStackPipeline / SelfOrganizingSystem
"""
import json
import hashlib
import random
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, OrderedDict
from collections import OrderedDict as OrdDict
_logger = logging.getLogger(__name__)

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError as e:
    _logger.debug("pipeline 执行失败: %s", e)
    PROJECT_ROOT = Path(__file__).resolve().parents[7]

import torch
import torch.nn as nn

from common.L1_0_definitions.types.self.evolving.types import (
    TrainingLogEntry,
    HardwareProfile,
    PipelineNode
)
from common.L4_0_engines.modeling import SelfAssemblingModel
from common.L3_0_base import BaseModule

logger = logging.getLogger("SelfOrganizingSystem")



class TrainingLogReplay(BaseModule):
    """
    权重不是固定文件 — 是 seed + 训练日志重放的结果。

    流程:
      1. 启动时: 读取 seed + training_log.jsonl
      2. 用 seed 初始化模型 (随机权重)
      3. 逐条重放 training_log 中的训练步骤
      4. 每步: forward → loss → backward → optimizer.step()
      5. 重放完成后: 权重 = 最新训练状态

    保存的不是 .pt, 而是:
      data/self_evolving/
      ├── seed.json            # 随机种子 + 模型初始化参数
      ├── training_log.jsonl   # 每步训练记录
      ├── snapshots/           # 快照 (仅持久化用, 不用于加载)
      └── state.json           # 当前状态 (step, checksum)
    """

    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or PROJECT_ROOT / "data" / "self_evolving"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.seed_path = self.data_dir / "seed.json"
        self.log_path = self.data_dir / "training_log.jsonl"

        self.log: List[TrainingLogEntry] = []
        self.current_step = 0
        self._loaded = False
        self._seed = 42
        self._recent_losses: List[float] = []

    def init_seed(self, seed: int = None, model_params: dict = None):
        self._seed = seed or random.randint(0, 2**32 - 1)
        random.seed(self._seed)
        np.random.seed(self._seed)
        torch.manual_seed(self._seed)

        with open(self.seed_path, "w") as f:
            json.dump({"seed": self._seed, "created": datetime.now().isoformat(),
                       "params": model_params or {}}, f, indent=2)

    def load_log(self) -> bool:
        if not self.log_path.exists():
            return False
        self.log = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entry = json.loads(line)
                        self.log.append(TrainingLogEntry(
                            step=entry["step"], loss=entry["loss"],
                            self_p=entry.get("self_p", 0), entropy=entry.get("entropy", 0),
                            n_concepts=entry.get("n_concepts", 0),
                            weight_checksum=entry["checksum"],
                            gradient_norm=entry.get("grad_norm", 0),
                            lr=entry.get("lr", 0.0003),
                            concepts_added=entry.get("concepts_added", []),
                            text_sample=entry.get("text", ""),
                        ))
                    except (json.JSONDecodeError, KeyError) as e:
                        logger.warning("load_log 执行失败: %s", e)
        self.current_step = len(self.log)
        self._loaded = True
        return True

    def log_step(self, loss: float, model: nn.Module, self_p: float = 0,
                 entropy: float = 0, n_concepts: int = 0, grad_norm: float = 0,
                 lr: float = 0.0003, concepts_added: List[str] = None,
                 text: str = ""):
        checksum = self._compute_checksum(model)
        entry = TrainingLogEntry(
            step=len(self.log) + 1, loss=loss, self_p=self_p,
            entropy=entropy, n_concepts=n_concepts,
            weight_checksum=checksum, gradient_norm=grad_norm,
            lr=lr, concepts_added=concepts_added or [],
            text_sample=text,
        )
        self.log.append(entry)
        self.current_step = len(self.log)

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def verify_integrity(self, model: nn.Module, at_step: int = -1) -> Tuple[bool, str]:
        if at_step < 0:
            at_step = len(self.log)
        if at_step == 0 or at_step > len(self.log):
            return False, "步骤超出范围"
        expected = self.log[at_step - 1].weight_checksum
        actual = self._compute_checksum(model)
        if expected == actual:
            return True, f"Step {at_step} 校验通过"
        return False, f"Step {at_step} 校验失败: 期望={expected[:12]}... 实际={actual[:12]}..."

    def get_seed(self) -> int:
        if self.seed_path.exists():
            with open(self.seed_path) as f:
                data = json.load(f)
                return data["seed"]
        return self._seed

    def _compute_checksum(self, model: nn.Module) -> str:
        hasher = hashlib.sha256()
        for name, param in sorted(model.state_dict().items()):
            hasher.update(name.encode())
            # 采样式哈希，避免大张量全量转numpy导致内存溢出
            # [设备修复] flat 已显式 .cpu()，idx 必须同设备；否则默认设备为
            # xpu 时 torch.linspace 落在 xpu → flat[idx] 设备错配 RuntimeError。
            flat = param.detach().cpu().to(torch.float32).reshape(-1)
            n = flat.numel()
            if n > 1024:
                # 均匀采样1024个点（显式 cpu，防止全局默认设备偏离）
                idx = torch.linspace(0, n - 1, 1024, dtype=torch.long, device="cpu")
                sampled = flat[idx]
            else:
                sampled = flat
            hasher.update(sampled.numpy().tobytes())
            hasher.update(str(n).encode())
        return hasher.hexdigest()[:16]


class WeightStackPipeline(BaseModule):
    """
    每次训练产出的权重 → 清洗 → 与历史权重合并 → 格式验证 → 重新加载

    流程:
      raw_weights (刚训练完)
        → weight_refinery.scan + prune + quantize
        → runtime_merge_orchestrator.merge(策略=EWC/EMA/SOUP)
        → shape_verify (检查各层是否匹配模型期望)
        → format_check (检查 dtype / nan / inf)
        → model.load_state_dict(cleaned_weights)
    """

    def __init__(self, model: nn.Module, replay: TrainingLogReplay = None):
        self.model = model
        self.replay = replay
        self.stack_count = 0
        self.cleaned_count = 0
        self.merge_history: List[dict] = []
        self.verify_errors: List[dict] = []
        self._baseline_shapes: Dict[str, tuple] = None
        self._history_weights: List[OrdDict] = []
        self._max_history = 5

    def capture_baseline(self):
        self._baseline_shapes = {
            name: tuple(param.shape) for name, param in self.model.named_parameters()
        }

    def _shape_verify(self, weights: Dict[str, torch.Tensor]) -> Tuple[bool, str]:
        if self._baseline_shapes is None:
            self.capture_baseline()
        for name, expected_shape in self._baseline_shapes.items():
            if name not in weights:
                return False, f"缺少层: {name}"
            if weights[name].shape != expected_shape:
                return False, f"形状不匹配: {name} 期望{expected_shape} 实际{weights[name].shape}"
        return True, "ok"

    def _format_check(self, weights: Dict[str, torch.Tensor]) -> Tuple[bool, str]:
        for name, t in weights.items():
            if torch.isnan(t).any():
                return False, f"NaN 在 {name}"
            if torch.isinf(t).any():
                return False, f"Inf 在 {name}"
            # [修复] LayerNorm/BatchNorm/SNN 参数天然有固定初始化值，允许低方差
            if t.numel() > 10 and t.std() < 1e-12:
                _ln_norm = any(k in name for k in ('ln', 'norm', 'LayerNorm', 'BatchNorm'))
                _snn = any(k in name for k in ('spiking', 'snn', 'pulse', 'stdp'))
                _is_small = t.numel() <= 2048  # 小维度参数允许低方差
                if _ln_norm or _snn or _is_small:
                    continue
                return False, f"零方差: {name}"
        return True, "ok"

    def clean_and_merge(self, current_weights: OrdDict,
                        history_weights: List[OrdDict] = None,
                        strategy: str = "EMA",
                        prune_threshold: float = 0.001) -> Tuple[OrdDict, dict]:
        """训练后权重清洗 + 历史叠加 + 验证 + 回写模型

        Args:
            current_weights: 当前训练后的 state_dict
            history_weights: 历史权重快照列表 (EMA 合并用)，None 则用内部积累
            strategy: 合并策略 — EMA(指数移动平均) / EWC(弹性权重巩固) / RAW(不合并)
            prune_threshold: 小于该绝对值的权重置零 (稀疏化)

        Returns:
            (final_weights, report)
        """
        report = {"step": self.stack_count, "cleaned": False, "merged": False,
                  "verified": False, "errors": []}

        # 1. 清洗: 剪枝小权重 + NaN/Inf 过滤
        cleaned = OrdDict()
        pruned_count = 0
        total_count = 0
        for name, param in current_weights.items():
            w = param.detach().clone().float()
            if prune_threshold > 0:
                mask = w.abs() > prune_threshold
                sparsity = mask.float().mean().item()
                total_count += w.numel()
                pruned_count += (w.numel() - int(mask.sum().item()))
                if sparsity < 0.95:
                    w = w * mask.float()
            cleaned[name] = w

        pruned_pct = pruned_count / max(total_count, 1) * 100
        report["pruned_pct"] = round(pruned_pct, 2)
        report["cleaned"] = True
        self.cleaned_count += 1

        # 2. 历史叠加 (EMA 策略)
        hw = history_weights if history_weights is not None else self._history_weights
        if hw and strategy != "RAW":
            merged = OrdDict()
            alpha = 0.7  # 当前权重占 70%
            for name in cleaned:
                history_stack = [h[name].float() for h in hw if name in h]
                if history_stack:
                    hist_avg = torch.stack(history_stack).mean(dim=0)
                    merged[name] = alpha * cleaned[name] + (1 - alpha) * hist_avg
                else:
                    merged[name] = cleaned[name]
            report["merged"] = True
            report["strategy"] = strategy
            report["history_count"] = len(hw)
            final_weights = merged
        else:
            final_weights = cleaned

        # 3. 验证: shape + format
        shape_ok, shape_msg = self._shape_verify(final_weights)
        if not shape_ok:
            report["errors"].append(f"shape: {shape_msg}")
            self.verify_errors.append({"step": self.stack_count, "type": "shape", "msg": shape_msg})

        format_ok, format_msg = self._format_check(final_weights)
        if not format_ok:
            report["errors"].append(f"format: {format_msg}")
            self.verify_errors.append({"step": self.stack_count, "type": "format", "msg": format_msg})

        report["verified"] = shape_ok and format_ok

        # 4. 回写模型 (只覆盖匹配的 key)
        if report["verified"]:
            loadable = OrdDict()
            model_sd = self.model.state_dict()
            for name, w in final_weights.items():
                if name in model_sd:
                    loadable[name] = w.float()
            try:
                self.model.load_state_dict(loadable, strict=False)
                report["loaded"] = True
            except Exception as e:
                report["errors"].append(f"load: {e}")

        # 5. 积累历史快照 (用于后续 EMA 叠加)
        snapshot = OrdDict()
        for name, w in final_weights.items():
            snapshot[name] = w.detach().clone()
        self._history_weights.append(snapshot)
        if len(self._history_weights) > self._max_history:
            self._history_weights.pop(0)

        self.stack_count += 1
        self.merge_history.append(report)
        return final_weights, report

    def get_stats(self) -> dict:
        last_merge = self.merge_history[-1] if self.merge_history else {}
        return {
            "stacks": self.stack_count, "cleaned": self.cleaned_count,
            "verify_errors": len(self.verify_errors),
            "last_verify_errors": [e["msg"][:60] for e in self.verify_errors[-3:]],
            "last_pruned_pct": last_merge.get("pruned_pct", 0),
            "last_merged": last_merge.get("merged", False),
            "last_history_count": last_merge.get("history_count", 0),
            "history_size": len(self._history_weights),
        }


class SelfOrganizingSystem(BaseModule):
    """
    不固定的系统管道 — 按硬件 + Born 分布动态决定哪些管道运行。

    管道决策:
      有摄像头 + Born[感知] > 0.02 → 启用视觉感知管道
      有麦克风 + Born[语言] > 0.02 → 启用音频感知管道
      RAM > 8G + Born[学习] > 0.02 → 启用训练管道
      Born[好奇心] > 0.03 → 启用搜索管道
      NPU可用 → 优先推理管道
    """

    PIPELINE_TEMPLATES = {
        "vision_perception": PipelineNode(
            name="vision_perception", module_path="common.L3_0_base.models_cognitive.embodied.execution",
            frequency_hz=15, priority=80,
            born_required={"感知": 0.02},
        ),
        "audio_perception": PipelineNode(
            name="audio_perception", module_path="common.L4_0_engines.cognitive.perception.loops.audio",
            frequency_hz=20, priority=70,
            born_required={"语言": 0.02},
        ),
        "consciousness_loop": PipelineNode(
            name="consciousness_loop", module_path="common.L4_0_engines.cognitive.consciousness.variants.daemon",
            frequency_hz=2, priority=100,
        ),
        "training_loop": PipelineNode(
            name="training_loop", module_path="common.L5_0_core.online_train",
            frequency_hz=0.5, priority=60,
            born_required={"学习": 0.02},
        ),
        "search_loop": PipelineNode(
            name="search_loop", module_path="common.L5_0_core.born_curiosity",
            frequency_hz=0.2, priority=50,
            born_required={"知识": 0.03},
        ),
        "mirror_loop": PipelineNode(
            name="mirror_loop", module_path="common.L5_0_core.mirror_mind",
            frequency_hz=0.05, priority=30,
            born_required={"认知": 0.05},
        ),
        "sleep_loop": PipelineNode(
            name="sleep_loop", module_path="common.L5_0_core.meditation_optimizer",
            frequency_hz=0.01, priority=20,
            born_required={"自我": 0.30},
        ),
        "desktop_loop": PipelineNode(
            name="desktop_loop", module_path="common.L5_0_core.ai_desktop",
            frequency_hz=1, priority=75,
        ),
        "distributed_loop": PipelineNode(
            name="distributed_loop", module_path="common.L5_0_core.distributed_compute",
            frequency_hz=0.3, priority=40,
        ),
    }

    def __init__(self, hardware: HardwareProfile = None, H=None):
        self.hardware = hardware or SelfOrganizingSystem._detect_hardware()
        self.H = H
        self.active_pipelines: Dict[str, PipelineNode] = {}
        self._topology: Dict = {}
        # [P558续 规则E/P363] 管道模板配置化：优先配置路由加载
        # （configs/common/registries/self_evolving_pipelines.yaml），
        # 失败回退代码内 PIPELINE_TEMPLATES（兼容旧调用方）。
        self._pipeline_templates: Dict[str, PipelineNode] = (
            self._load_pipeline_config())
        # module_exists 核验缓存（仅登记态，不 import 避免 heartbeat 开销）
        self._module_exists: Dict[str, bool] = self._probe_module_exists()

    @staticmethod
    def _detect_hardware() -> HardwareProfile:
        return SelfAssemblingModel._detect_hardware()

    # ── [P558续 规则E/P363] 管道模板配置化 ─────────────────────────
    @staticmethod
    def _load_pipeline_config() -> Dict[str, PipelineNode]:
        """从配置加载管道模板；失败回退代码内 PIPELINE_TEMPLATES。

        配置来源: configs/common/registries/self_evolving_pipelines.yaml。
        加载顺序（与 AutonomousPerceptionLoop._load_config 同款降级模式）：
          1) config_router 路由（短名 self_evolving_pipelines /
             自动扫描名 common_registries_self_evolving_pipelines）
          2) 相对路径直读（configs 相对项目根）
        配置结构: pipelines: [{id, module_path, frequency_hz, priority,
        born_required, module_exists, enabled}]
        """
        import os
        cfg = None
        # ① 配置路由优先（规则 1.1/P327：不硬编码路径）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            for cand in ("self_evolving_pipelines",
                         "common_registries_self_evolving_pipelines"):
                try:
                    cfg = load_yaml_config(cand)
                    if cfg:
                        break
                except Exception as e:  # noqa: BLE001 — 候选路由逐项降级
                    logger.debug("_load_pipeline_config 执行失败: %s", e)
                    continue
        except Exception as e:  # noqa: BLE001 — 路由不可用降级
            logger.debug("_load_pipeline_config 执行失败: %s", e)
        # ② 相对路径直读兜底
        if not cfg or not (cfg or {}).get("pipelines"):
            try:
                with open(
                    os.path.join(str(PROJECT_ROOT), "configs", "common",
                                 "registries", "self_evolving_pipelines.yaml"),
                    "r", encoding="utf-8",
                ) as f:
                    import yaml
                    cfg = yaml.safe_load(f)
            except Exception as e:  # noqa: BLE001 — 直读降级
                logger.debug("_load_pipeline_config 执行失败: %s", e)
                cfg = None
        items = (cfg or {}).get("pipelines") or []
        if not items:
            logger.warning("自演化管道配置不可用，回退代码模板")
            return dict(SelfOrganizingSystem.PIPELINE_TEMPLATES)
        templates: Dict[str, PipelineNode] = {}
        for it in items:
            pid = it.get("id")
            if not pid:
                continue
            templates[pid] = PipelineNode(
                name=pid,
                module_path=it.get("module_path", ""),
                frequency_hz=float(it.get("frequency_hz", 0)),
                priority=int(it.get("priority", 0)),
                born_required=dict(it.get("born_required") or {}),
            )
            # module_exists/enabled 作为节点附加属性（organize 决策用）
            templates[pid].module_exists = bool(it.get("module_exists", True))
            templates[pid].enabled = bool(it.get("enabled", True))
        if templates:
            return templates
        return dict(SelfOrganizingSystem.PIPELINE_TEMPLATES)

    def _probe_module_exists(self) -> Dict[str, bool]:
        """登记态 module_exists 核验（importlib.util.find_spec，不真正 import）。

        配置已标注 module_exists 的以配置为准；未标注的用 find_spec 探测。
        """
        import importlib.util
        result: Dict[str, bool] = {}
        for pid, node in self._pipeline_templates.items():
            marked = getattr(node, "module_exists", None)
            if marked is not None:
                result[pid] = marked
                continue
            try:
                result[pid] = importlib.util.find_spec(node.module_path) is not None
            except Exception as e:  # noqa: BLE001 — 探测降级
                logger.debug("_probe_module_exists 执行失败: %s", e)
                result[pid] = False
        return result

    def organize(self) -> Dict[str, PipelineNode]:
        self.active_pipelines = {}

        self.active_pipelines["consciousness_loop"] = self._pipeline_templates["consciousness_loop"]

        if self.hardware.camera_available:
            self._enable_if_born_ok("vision_perception")

        if self.hardware.mic_available:
            self._enable_if_born_ok("audio_perception")

        if self.hardware.ram_mb > 8000:
            self._enable_if_born_ok("training_loop")

        self._enable_if_born_ok("search_loop")
        self._enable_if_born_ok("desktop_loop")
        # [P558续] 自动感知主循环（真实后台线程，start.py 装配；此处登记拓扑）
        self._enable_if_born_ok("autonomous_perception")

        if self.hardware.cpu_cores >= 4:
            self._enable_if_born_ok("distributed_loop")

        self._enable_if_born_ok("mirror_loop")
        self._enable_if_born_ok("sleep_loop")

        sorted_pipes = sorted(self.active_pipelines.values(),
                             key=lambda p: -p.priority)
        self._topology = {
            "hardware": {
                "cpu": self.hardware.cpu_cores, "ram_mb": self.hardware.ram_mb,
                "gpu": self.hardware.gpu_type, "npu": self.hardware.npu_available,
                "camera": self.hardware.camera_available, "mic": self.hardware.mic_available,
            },
            "total_pipelines": len(sorted_pipes),
            "active_count": len(sorted_pipes),
            # [P558续] 诚实标注：因模块缺失/禁用被剔除的管道
            "excluded_missing_modules": [
                pid for pid, exists in self._module_exists.items() if not exists
            ],
            "pipelines": [
                {"name": p.name, "hz": p.frequency_hz, "priority": p.priority,
                 "born_cond": p.born_required}
                for p in sorted_pipes
            ],
        }
        return self.active_pipelines

    def _enable_if_born_ok(self, pipe_name: str):
        template = self._pipeline_templates.get(pipe_name)
        if template is None:
            return
        # [P558续] 诚实闸门：模块缺失或配置禁用 → 不启用（假管道不再计入拓扑）
        if not self._module_exists.get(pipe_name, True):
            return
        if getattr(template, "enabled", True) is False:
            return
        if not template.born_required:
            self.active_pipelines[pipe_name] = template
            return

        if self.H is None:
            return
        # [修复 2026-08-18] 状态向量可能为 xpu/cuda 设备 tensor——np.abs() 隐式
        # numpy() 报 "can't convert xpu:0 device type tensor to numpy"。
        # 显式 detach().cpu() 后再 numpy，保证编排层设备无关（L8：异常跳过管道）。
        try:
            _sv = self.H._state_vec
            if hasattr(_sv, "detach"):  # torch tensor（可能 xpu/cuda）
                _sv = _sv.detach().cpu().numpy()
            else:
                _sv = np.asarray(_sv)
            probs = np.abs(_sv) ** 2
        except Exception as e:  # noqa: BLE001 — L8 编排降级
            logger.debug("_enable_if_born_ok 执行失败: %s", e)
            return
        all_met = True
        for concept, min_p in template.born_required.items():
            idx = self.H._basis.get(concept, -1)
            if idx < 0 or idx >= len(probs):
                all_met = False
                break
            if float(probs[idx]) < min_p:
                all_met = False
                break
        if all_met:
            self.active_pipelines[pipe_name] = template

    def get_topology(self) -> dict:
        return self._topology

    def heartbeat(self):
        self.organize()
