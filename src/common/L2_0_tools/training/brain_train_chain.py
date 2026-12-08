# -*- coding: utf-8 -*-
"""
全脑含参组件训练链（Phase 7.1 P0-2 补丁模块）

定位：Phase 7 补丁扩展 — 全脑含参组件训练覆盖专项
  - 从 configs/services/training/brain_trainable_components.yaml（P0-1 盘点产物）动态加载 39 含参组件
  - 按脑区分批（每批 5-8 组件），跨窗口训练覆盖全脑（用户硬约束：整脑训练）
  - 冷启动原则：加载时强制覆盖 auto_load_weights=False，不加载任何外部权重
  - 动态激活 + 优雅降级（L13）：加载/forward 失败 log warning + 记录原因，不 crash

补丁方式（用户方法论）：
  - 本文件是"补丁模块"：39 组件加载/分批/训练驱动逻辑全部在此
  - cold_start.py 仅插 import + 配置源切换接线（≤5 行增量），代码量不膨胀
  - 不新建训练框架（L16）：本模块的训练驱动器仅做 forward→loss→backward→step
    基本编排（组件异构，无法统一链路），不重复实现引擎的状态机/日志/checkpoint 管理；
    5 组件 fast-path 仍走 UnifiedPipelineEngine.train()
"""
from __future__ import annotations

import importlib
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("brain_train_chain")

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

# P0-1 盘点生成的含参组件清单（默认配置源）
# P327: 通过配置路由加载，不再硬编码路径
# [2026-10-08 修复] 配置路由懒加载：模块加载期调用 _get_cfg 会触发配置自动
# 扫描重入（扫描可能再 import 本模块 → 半初始化 NameError），改为首次使用时解析。
_DEFAULT_INVENTORY = os.path.join(
    _PROJECT_ROOT, "configs", "training", "brain_trainable_components.yaml")  # 降级用当前路径
_routed_inventory = None


def _get_default_inventory() -> str:
    """首次调用时经配置路由解析默认组件清单（模块加载期不触发扫描）。"""
    global _routed_inventory
    if _routed_inventory is None:
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg,
            )
            _routed = _get_cfg("brain_trainable_components", required=False)
            if _routed:
                _routed_inventory = _routed
        except Exception as e:
            logger.warning("_get_default_inventory 操作失败: %s", e)
    return _routed_inventory or _DEFAULT_INVENTORY

# 统一 forward 尝试的候选输入维度（与各组件默认输入尺寸匹配的常见值）
_CANDIDATE_DIMS = [8, 16, 32, 64, 128, 256]
# [2026-08-19 维度自适应] 参数推断输入维度的上限（防 262144 类超大矩阵 OOM）
_MAX_INFER_DIM = 2048
# forward 尝试的方法顺序（组件接口各异）：
#   forward → __call__ → encode → step → predict → bridge → project
#   （补丁 2026-08-19 接口适配：覆盖无 forward 仅 encode/step/bridge/project 的组件）
_CALL_ORDERS = ("forward", "__call__", "encode", "step", "predict", "bridge", "project")
# dict 输入形态的候选键名（部分编码器接受 dict 而非裸张量）
_DICT_KEYS = ("input", "inputs", "x", "features", "data", "state",
              "visual", "language", "modalities", "sensory_inputs", "current_state")
# dict 返回值的语义键优先顺序（_to_float_tensor 提取训练目标）
_OUTPUT_KEYS = ("logits", "output", "prediction", "fused", "relay", "state",
                "neural_output", "concatenated", "features", "symbolic_representation")


def _candidate_inputs(dim: int) -> List[Tuple[str, Any]]:
    """为探测生成候选输入：维度 × 形状 × 数据类型

    使用 batch=4 多样本输入：不同样本激活不同分支（如 spike 发放/attention 投影），
    提高训练时各组件参数获得非零梯度的覆盖率（V1）。

    补丁 2026-08-19 接口适配：补充
      - 1d_float   （HilbertConsciousnessSpace 等接受 (D,) 实值输入）
      - 3d_img     （AudioEncoder 等 (B,C,L) 音频/序列输入）
      - 4d_img     （VisionEncoder 等 (B,3,H,W) 图像输入）
      - 5d_spike   （SpikingCNN/LIFNeuronArray 等 (B,C,H,W,T) 脉冲序列）

    返回 [(kind, tensor), ...]，kind 用于 recipe 缓存后按同型输入复用。
    """
    import torch
    hw = min(dim, 32)   # 图像/脉冲空间维度封顶，避免大 dim 探测爆炸
    return [
        ("1d_float", torch.randn(dim, dtype=torch.float32)),
        ("2d_float", torch.randn(4, dim, dtype=torch.float32)),
        ("3d_float", torch.randn(4, dim, 8, dtype=torch.float32)),
        ("3d_seq", torch.randn(4, 8, dim, dtype=torch.float32)),      # (B, S, D) transformer 序列
        ("3d_img", torch.randn(4, 3, dim, dtype=torch.float32)),
        ("3d_mono", torch.randn(4, 1, dim, dtype=torch.float32)),     # (B, 1, L) 单声道音频
        ("4d_float", torch.randn(4, 1, dim, dim, dtype=torch.float32)),
        ("4d_img", torch.randn(4, 3, hw, hw, dtype=torch.float32)),
        ("5d_spike", torch.randn(4, 1, hw, hw, 8, dtype=torch.float32)),
        ("int_2d", torch.randint(0, 200, (4, dim), dtype=torch.long)),
        # numpy 形态（adapter 专用：np 输入契约组件，如小脑/世界模型观测）
        ("np_2d", np.random.rand(4, dim).astype(np.float32)),
        ("np_hw3", np.random.rand(dim, dim, 3).astype(np.float32)),     # (H, W, 3) 单张图像（H 由 dim 控制）
        ("np_4d_img", np.random.rand(4, 3, hw, hw).astype(np.float32)),
    ]


def _infer_input_dims(inst: Any, max_dim: int = _MAX_INFER_DIM) -> List[int]:
    """[2026-08-19 维度自适应] 从组件参数/层结构推断输入维度候选。

    规则（配置驱动替代硬编码 dim）：
      - nn.Linear.in_features / nn.Conv1d/2d/3d.in_channels / nn.Embedding.embedding_dim
      - **非方阵维度变换层优先**：in_features != out_features 的 Linear 是网络输入/编码侧
        （如 JEPAEncoder 的 encoder Linear(512,256)，而 projection_head Linear(256,256)
        是方阵投影头，排后），避免取到投影头/注意力内部维度
      - 按层定义顺序收集、去重但**不排序**
      - 过滤 0 / 超上限（_MAX_INFER_DIM，防 262144 类矩阵 OOM）/ 去重

    返回 [] 表示组件无可推断层（无 nn.Linear/Conv/Embedding）。
    """
    import torch
    front: List[int] = []   # 非方阵（输入/编码侧）优先
    back: List[int] = []    # 方阵投影头/注意力内部
    for m in inst.modules():
        if isinstance(m, torch.nn.Linear):
            d = int(m.in_features)
            (front if m.out_features != d else back).append(d)
        elif isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            d = int(m.in_channels)
            (front if m.out_channels != d else back).append(d)
        elif isinstance(m, torch.nn.Embedding):
            back.append(int(m.embedding_dim))
    uniq: List[int] = []
    for d in front + back:
        if d <= 0 or d > max_dim or d in uniq:
            continue
        uniq.append(d)
    return uniq


def _deterministic_variants(kind: str, dim: int, n: int = 3) -> List[Any]:
    """[2026-08-19 脑区响应测试] 按输入形态生成 n 个确定性刺激变体。

    **明示合成（P102 纪律）**：此为机制验证用确定性刺激（全零/全一/渐变），
    非真实采集数据——验证组件对输入变化的区分响应，不冒充真实感知结果。

    变体（值域 0~1，差异显著）：0=全零 / 1=全一 / 2=渐变（arange 归一化）。
    返回列表长度 = n（n>3 时从 3 个基础变体循环补充扰动）。
    """
    import torch
    import numpy as np

    hw = min(dim, 32)
    lin = torch.arange(dim, dtype=torch.float32) / max(dim - 1, 1)
    ones = torch.ones(dim, dtype=torch.float32)
    zeros = torch.zeros(dim, dtype=torch.float32)
    base = [zeros, ones, lin]

    def _fill(x: torch.Tensor) -> Any:
        if kind == "1d_float":
            return x
        if kind == "2d_float":
            return x.unsqueeze(0).expand(4, -1).clone()
        if kind == "3d_float":
            return x.unsqueeze(0).unsqueeze(2).expand(4, -1, 8).clone()
        if kind == "3d_seq":
            return x.unsqueeze(0).unsqueeze(0).expand(4, 8, -1).clone()
        if kind == "3d_img":
            return x.unsqueeze(0).unsqueeze(2).expand(4, 3, -1).clone()
        if kind == "3d_mono":
            return x.unsqueeze(0).unsqueeze(2).expand(4, 1, -1).clone()
        if kind == "4d_float":
            return x.view(1, 1, dim, 1).expand(4, 1, dim, dim).clone()
        if kind == "4d_img":
            base4 = x[:hw * hw].view(1, 1, hw, hw)
            return base4.expand(4, 3, hw, hw).clone()
        if kind == "5d_spike":
            base5 = x[:hw * hw].view(1, 1, hw, hw)
            return base5.unsqueeze(-1).expand(4, 1, hw, hw, 8).clone()
        if kind == "int_2d":
            return x.long().unsqueeze(0).expand(4, -1).clone() * 0
        if kind == "np_2d":
            return np.tile(x.numpy().reshape(1, -1), (4, 1)).astype(np.float32)
        if kind == "np_hw3":
            arr = x.numpy()[:dim]
            return np.stack([arr] * 3, axis=-1).astype(np.float32)
        if kind == "np_4d_img":
            return np.tile(x.numpy()[:hw * hw].reshape(1, 1, hw, hw),
                           (4, 3, 1, 1)).astype(np.float32)
        return x

    out = [_fill(v) for v in base]
    # n>3：基础变体间插入扰动（保持确定性，seeded 固定序列）
    if n > 3:
        rng = np.random.default_rng(7)
        proto = _fill(lin)
        while len(out) < n:
            noise = rng.random(tuple(proto.shape)).astype(np.float32)
            out.append(proto * 0.5 + noise * 0.5)
    return out[:n]


from common.L2_0_tools.training.brain_train_audit_mixin import BrainTrainAuditMixin
from common.L2_0_tools.training.brain_train_forward_mixin import BrainTrainForwardMixin

class BrainTrainChain(BrainTrainForwardMixin, BrainTrainAuditMixin):
    """全脑含参组件训练链

    职责：
      1. 从清单配置文件动态加载 39 含参组件（失败降级，L13）
      2. 按脑区分批，供跨窗口训练使用（每批 5-8 组件）
      3. 提供统一 forward/loss/backward 驱动器（组件异构适配）
      4. 输出 L13 激活报告（成功/失败/原因）

    [2026-08-19 双链合一] 新增单例 + 单步窗口训练：
      - get_instance()：懒加载单例（主训练引擎 run_unified_step 按间隔调度用）
      - train_window_step()：驱动当前窗口一步（forward→loss→backward→step），
        独立优化器（不并入主优化器——补丁8-4 教训：1.9 亿参数进主优化器
        每步 zero_grad/step 遍历开销过大）
    """

    _instance: Optional["BrainTrainChain"] = None

    @classmethod
    def get_instance(cls) -> "BrainTrainChain":
        """懒加载单例：首次调用 load_all + 探测 + 数据源接入（供主训练链合一调度）"""
        if cls._instance is None:
            cls._instance = cls().load_all()
            cls._instance._probe_all_forward()
            try:
                from common.L2_0_tools.training.cold_start import ColdStartDataPipeline
                dp = ColdStartDataPipeline()
                cls._instance.set_real_data_provider(dp.next_batch)
            except Exception as e:
                logger.warning("get_instance 操作失败: %s", e)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试/重载用：清空单例"""
        cls._instance = None

    def __init__(self,
                 inventory_path: Optional[str] = None,
                 component_specs: Optional[Dict[str, Dict[str, Any]]] = None):
        self._inventory_path = inventory_path or _get_default_inventory()
        if component_specs is not None:
            self._specs: Dict[str, Dict[str, Any]] = component_specs
        else:
            self._specs = self._load_inventory(self._inventory_path)
        # 清单为空（配置文件缺失/损坏）→ fallback 到冷启动 5 组件 fast-path
        # （延迟 import 避免与 cold_start 循环依赖；cold_start 已模块级 import 本模块）
        if not self._specs:
            try:
                from common.L2_0_tools.training.cold_start import _DEFAULT_COMPONENT_SPECS
                self._specs = dict(_DEFAULT_COMPONENT_SPECS)
                logger.warning("含参组件清单为空，fallback 到冷启动 5 组件 fast-path")
            except Exception as e:  # noqa: BLE001
                logger.warning("fallback 到 fast-path 失败: %s", e)
                self._specs = {}
        self._components: Dict[str, Any] = {}
        self._failed: Dict[str, str] = {}
        self._region_of: Dict[str, str] = {}
        self._forward_failed: Dict[str, str] = {}
        self._forward_recipe: Dict[str, Tuple[int, str, Optional[str], str]] = {}
        self._forward_ok: set = set()  # 训练中成功 forward 的组件（参与梯度覆盖目标）
        self._not_trainable: set = set()  # 登记不可训练组件（adapter.not_trainable，无 forward 实现）
        # [2026-08-27 B 模式自训练] 组件内部 backward 的自训练件（adapter.train_method，
        # 如世界模型 train_sensory_step）：不走 A 模式联合 loss 图，由 _drive_self_train 调度
        self._self_train_ok: set = set()
        self._last_self_train_metrics: Dict[str, Any] = {}  # 最近一次 B 模式自训练指标
        self._covered_param_ids: set = set()  # 训练全程出现过非零梯度的参数 id（V1 分子）
        self._grad_reached_ids: set = set()  # 训练全程被梯度触达(grad非None)的参数 id（V1 分母）
        self._region_order: List[str] = []
        self._data_provider = None  # 真实数据源（SensorDataBridge/本地语料），训练优先使用（P0-2）
        self._last_batch_meta: Dict[str, Any] = {}  # 最近批次来源标注（_source/_simulated）
        # [2026-08-19 双链合一] 单步窗口训练状态
        self._window_cursor: int = 0
        self._window_optimizer: Optional[Any] = None
        self._window_batches: List[List[str]] = []

    # ── P0-2 真实数据源接入（训练路径"有身体"） ──

    def set_real_data_provider(self, provider) -> "BrainTrainChain":
        """设置真实数据源（可调用对象，返回批次 dict：vision/audio/touch/text + _source/_simulated）

        数据优先级（用户硬约束：真实优先，模拟明确标注）：
          1. 真实传感器/本地语料批次（provider 返回）
          2. [规则R 2026-10-08] 无真实数据 → 显式 unavailable（跳过训练窗口）；
             模拟仅显式 provider（simulated 标注），禁止自动降级 randn
        """
        self._data_provider = provider
        logger.info("真实数据源已接入训练链: %s", getattr(provider, "__name__", provider))
        return self

    def _external_inputs_from_batch(self, batch: Dict[str, Any]) -> Dict[str, Tuple[str, Any]]:
        """把真实批次转成组件外部输入 {组件名: (kind, tensor)}

        模态匹配规则：组件名含 vision/visual → 用 vision 特征；audio/auditory → audio；
        touch → touch；其余组件无外部输入（回退 randn 模拟）。
        特征向量由批次原始数组压成（复用 cold_start._feature_vector）。
        """
        import torch
        from common.L2_0_tools.training.cold_start import _feature_vector
        external: Dict[str, Tuple[str, Any]] = {}
        fv = _feature_vector
        mapping = {
            "vision": ("2d_float", fv(batch.get("vision"), 64)),
            "audio": ("2d_float", fv(batch.get("audio"), 32)),
            "touch": ("2d_float", fv(batch.get("touch"), 16)),
        }
        for name in self._components:
            n_lower = name.lower()
            for key, (kind, vec) in mapping.items():
                if batch.get(key) is None:
                    continue
                if key == "vision" and ("vision" in n_lower or "visual" in n_lower):
                    external[name] = (kind, torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0))
                elif key == "audio" and ("audio" in n_lower or "auditory" in n_lower):
                    external[name] = (kind, torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0))
                elif key == "touch" and "touch" in n_lower:
                    external[name] = (kind, torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0))
        return external

    # ── 清单加载 ──

    def _load_inventory(self, path: str) -> Dict[str, Dict[str, Any]]:
        """读取含参组件清单（P0-1 产物），失败返回空 dict"""
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            comps = cfg.get("components", {})
            logger.info("含参组件清单加载: %s (%d 组件)", path, len(comps))
            return comps
        except Exception as e:  # noqa: BLE001 — 清单缺失时降级为空
            logger.warning("含参组件清单加载失败(降级为空): %s — %s", path, e)
            return {}

    # ── 动态加载 ──

    def _cold_start_kwargs(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """构造 kwargs；冷启动原则：剔除自动权重加载参数（不传即天然零权重）"""
        kw = dict(spec.get("kwargs", {}))
        for key in ("auto_load_weights", "weight_path", "checkpoint_path"):
            if key in kw:
                kw.pop(key)
                logger.info("组件 %s 剔除 %s（冷启动原则：不加载外部权重）",
                            spec.get("class_name", ""), key)
        return kw

    def _load_one(self, name: str, spec: Dict[str, Any]) -> Optional[Any]:
        """按 class_path/class_name 动态加载单个组件（失败记录原因返回 None）"""
        try:
            class_path = spec["class_path"]
            class_name = spec["class_name"]
            kwargs = self._cold_start_kwargs(spec)
            if class_path == "torch.nn":
                import torch.nn as nn
                cls = getattr(nn, class_name)
            else:
                mod = importlib.import_module(class_path)
                cls = getattr(mod, class_name)
            inst = cls(**kwargs)
            self._region_of[name] = spec.get("brain_region", "unknown")
            return inst
        except Exception as e:  # noqa: BLE001 — L13 优雅降级，记录原因
            self._failed[name] = f"{type(e).__name__}: {e}"
            logger.warning("组件加载失败(降级跳过): %s — %s", name, self._failed[name])
            return None

    def _is_excluded_param(self, name: str, pname: str) -> bool:
        """判断参数是否属于"排除梯度覆盖"的组件分支（配置驱动，非硬编码）

        用途：组件的认知意图/特殊分支（如四头注意力 W_I/intent 分支——L22 保留给
        认知意识矩阵）在普通统一驱动训练中结构性梯度恒 0，不参与训练，从 V1
        分母中排除。排除规则由 configs/services/training/brain_trainable_components.yaml 的
        exclude_grad_params 字段声明（前缀匹配）。
        """
        spec = self._specs.get(name, {})
        patterns = spec.get("exclude_grad_params") or []
        return any(pname.startswith(p) for p in patterns)

    def load_all(self) -> "BrainTrainChain":
        """动态加载清单中全部组件（enabled=True），输出激活报告"""
        self._components.clear()
        self._failed.clear()
        self._forward_failed.clear()
        for name, spec in self._specs.items():
            if not spec.get("enabled", True):
                continue
            inst = self._load_one(name, spec)
            if inst is not None:
                self._components[name] = inst
        # 脑区顺序（按清单首次出现顺序）
        seen: List[str] = []
        for name, region in self._region_of.items():
            if region not in seen:
                seen.append(region)
        self._region_order = seen
        logger.info("全脑组件加载完成: %d 成功 / %d 失败（%d 脑区）",
                    len(self._components), len(self._failed), len(seen))
        return self

    # ── 全脑可训练参数 ──

    def collect_trainable_params(self) -> List[Any]:
        """收集已激活组件的全部可训练参数"""
        params: List[Any] = []
        seen: set = set()
        for inst in self._components.values():
            for p in getattr(inst, "parameters", lambda: [])():
                if getattr(p, "requires_grad", False) and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def count_trainable(self) -> Tuple[int, int]:
        """返回 (参数张量数, 参数量合计)"""
        params = self.collect_trainable_params()
        return len(params), sum(int(p.numel()) for p in params)

    # ── 按脑区分批 ──

    def build_batches(self, batch_size: int = 6) -> List[List[str]]:
        """按脑区分批：同一脑区的组件尽量同批，每批 5-8 个组件"""
        by_region: Dict[str, List[str]] = {}
        for name, region in self._region_of.items():
            # [2026-08-27 B 模式自训练] 排除组件内部 backward 的自训练件（世界模型等）——
            # 它们不进 A 模式联合 loss 图，由 _drive_self_train 每步独立驱动
            if name in self._self_train_ok:
                continue
            by_region.setdefault(region, []).append(name)
        # 按脑区顺序把组件排成一批批
        ordered: List[str] = []
        for region in self._region_order:
            ordered.extend(by_region.get(region, []))
        batches: List[List[str]] = []
        for i in range(0, len(ordered), batch_size):
            batches.append(ordered[i:i + batch_size])
        if not batches:
            logger.warning("无组件可分批（全部加载失败）")
        return batches

    # ── 统一 forward 适配 ──

    def _to_float_tensor(self, out: Any) -> Optional[Any]:
        """把组件输出归一为 float 张量。

        补丁 2026-08-19 接口适配：支持
          - dict 返回值（按语义键优先提取，回退首个 tensor 值）
          - list/tuple 嵌套（递归提取首个 tensor 值）
          - 标量（float/int/np 标量 → 0 维张量）
        返回 None 表示无法提取（组件无可用输出）。
        """
        import torch
        if isinstance(out, dict):
            for key in _OUTPUT_KEYS:
                if key in out:
                    t = self._to_float_tensor(out[key])
                    if t is not None:
                        return t
            for v in out.values():  # 回退：任意键下的首个可用张量
                t = self._to_float_tensor(v)
                if t is not None:
                    return t
            return None
        if isinstance(out, (tuple, list)):
            for item in out:
                t = self._to_float_tensor(item)
                if t is not None:
                    return t
            return None
        if isinstance(out, torch.Tensor):
            if out.is_complex():
                return out.abs().float()
            return out.float()
        if isinstance(out, np.ndarray):
            t = torch.from_numpy(np.asarray(out, dtype=np.float32))
            if t.dim() == 0:
                return t.unsqueeze(0)
            return t
        if isinstance(out, (int, float, np.integer, np.floating)):
            return torch.tensor(float(out), dtype=torch.float32)
        return None

    def _apply_recipe(self, inst: Any,
                      recipe: Tuple[int, str, Optional[str], str],
                      grad_enabled: bool = True,
                      custom_x: Any = None) -> Optional[Any]:
        """按已探测的 recipe 驱动 forward（训练中复用，避免重复探测）

        [2026-08-19 脑区响应测试] custom_x 非 None 时用其替代随机候选输入
        （喂确定性模态刺激，形状须与 recipe.kind 匹配）。
        """
        import torch
        dim, method, key, kind = recipe
        x = custom_x
        if x is None:
            inputs = {k: v for k, v in _candidate_inputs(dim)}
            x = inputs.get(kind)
        if x is None:
            return None
        fn = getattr(inst, method)
        ctx = torch.enable_grad() if grad_enabled else torch.no_grad()
        with ctx:
            out = fn({key: x}) if key else fn(x)
        return self._to_float_tensor(out)

    def _apply_adapter(self, name: str, inst: Any, adapter: Dict[str, Any],
                       grad_enabled: bool = True) -> Tuple[Optional[Any], Optional[str]]:
        """配置驱动 adapter：处理多参数接口 / 特殊输入形态 / 不可训练登记

        清单 spec.adapter 字段（brain_trainable_components.yaml）：
          not_trainable: true      — 组件无可用 forward 实现（基类/占位），登记跳过不训练
          method: str              — 调用方法名（默认 forward）
          train_method: str        — [2026-08-27 B 模式自训练] 组件内部 backward 的自训练方法名
                                     （如世界模型 train_sensory_step）；声明后组件不走本 adapter
                                     forward（_apply_adapter 不再调用），改由 _drive_self_train 驱动：
                                     组件自负 backward 返回 metrics dict，系统只统一 optimizer.step()
          kind: str                — 输入形态（_candidate_inputs 的 kind，默认 2d_float）
          key: str                 — dict 输入键名（默认 None=裸张量）；key=__subspace__ 构造枚举键
          dim: int                 — 输入维度（默认 32）
          args: [{}]               — 多位置参数（每项 {kind, dim, key}，如 unified_vla_model 的 visual+language）
          kwargs: {k: v}           — 额外关键字参数（如 unified_vla_model 的 language）
          extract: str             — 返回 dict 时的提取键（默认走 _to_float_tensor 语义键）
          init: true               — 调用前先执行 inst.initialize()（懒加载组件，如 UnifiedVLAModel）
          setup_dims: {input_dim, output_dim}
                                   — 调用前先执行 inst.setup_dims(input_dim, output_dim)
                                     （DynamicArchitecture 等需先投影层才能 forward；input_dim
                                     缺省/auto 取适配 dim 或参数推断首个，output_dim 缺省= input_dim）

        返回 (float 张量输出, None) 或 (None, 失败原因)
        """
        import torch
        if adapter.get("not_trainable"):
            # 登记跳过：组件参数保留在实例，但不参与训练（无 forward 实现）
            self._not_trainable.add(name)
            return None, "登记不可训练（无可用 forward 实现）"
        if adapter.get("train_method"):
            # [2026-08-27 B 模式] 组件内部 backward 自训练件，不走 A 模式 adapter forward
            self._self_train_ok.add(name)
            return None, "B 模式自训练组件（train_method 声明），由 _drive_self_train 驱动"
        if adapter.get("init"):
            init_fn = getattr(inst, "initialize", None)
            if callable(init_fn):
                try:
                    init_fn()
                except Exception as e:  # noqa: BLE001 — L13
                    return None, f"initialize 失败: {type(e).__name__}: {e}"
        method = adapter.get("method", "forward")
        fn = getattr(inst, method, None)
        if fn is None:
            return None, f"adapter 方法不存在: {method}"
        # [2026-08-27 setup_dims 前置] DynamicArchitecture 等需先建投影层才能 forward
        setup_dims = adapter.get("setup_dims")
        if setup_dims:
            sd_input = setup_dims.get("input_dim", adapter.get("dim"))
            sd_output = setup_dims.get("output_dim")
            if sd_input in (None, "auto", ""):
                inferred = _infer_input_dims(inst) or [32]
                sd_input = inferred[0]
            sd_input = int(sd_input)
            if sd_output in (None, "auto", ""):
                sd_output = sd_input
            sd_output = int(sd_output)
            sd_fn = getattr(inst, "setup_dims", None)
            if not callable(sd_fn):
                return None, f"adapter 声明 setup_dims 但实例无该方法"
            try:
                sd_fn(sd_input, sd_output)
            except Exception as e:  # noqa: BLE001 — L13 优雅降级
                return None, f"setup_dims 失败: {type(e).__name__}: {e}"

        def _build(kind: str, dim: Any, key: Optional[str],
                   infer_index: int = 0):
            # [2026-08-19 维度自适应] dim 缺省/None/auto → 参数推断输入维度
            # （多参数 args 按索引依次取推断维度；空回退 32）
            if dim in (None, "auto", ""):
                inferred = _infer_input_dims(inst)
                dim = inferred[infer_index] if infer_index < len(inferred) else 32
            dim = int(dim)
            inputs = {k: v for k, v in _candidate_inputs(dim)}
            x = inputs.get(kind)
            if x is None:
                return None, f"adapter 输入形态未知: {kind}"
            if key == "__subspace__":
                # UniversalSubspace 等枚举键输入（SubspaceType.VISUAL）
                from common.L1_0_definitions.types.neural.subspace_types import SubspaceType
                return {SubspaceType.VISUAL: x}, None
            if key:
                return {key: x}, None
            return x, None

        ctx = torch.enable_grad() if grad_enabled else torch.no_grad()
        try:
            with ctx:
                args = adapter.get("args")
                if args:
                    call_args = []
                    for idx, a in enumerate(args):
                        v, err = _build(a.get("kind", "2d_float"),
                                        a.get("dim"), a.get("key"),
                                        infer_index=idx)
                        if err:
                            return None, err
                        call_args.append(v)
                    out = fn(*call_args, **dict(adapter.get("kwargs", {})))
                else:
                    kind = adapter.get("kind", "2d_float")
                    dim = adapter.get("dim")
                    key = adapter.get("key")
                    kwargs = dict(adapter.get("kwargs", {}))
                    # [2026-08-19 维度自适应] dim=auto → 遍历推断维度逐个尝试（成功即返回）
                    if dim in (None, "auto", ""):
                        inferred = _infer_input_dims(inst) or [32]
                        for cand in inferred:
                            v, err = _build(kind, cand, key)
                            if err:
                                continue
                            try:
                                out = fn(v, **kwargs)
                            except Exception:
                                continue
                            extract = adapter.get("extract")
                            if extract and isinstance(out, dict) and extract in out:
                                out = out[extract]
                            t = self._to_float_tensor(out)
                            if t is not None and t.numel() > 0:
                                return t, None
                        return None, (f"adapter 遍历推断维度均失败: "
                                      f"{inferred}（最后: {_build(kind, inferred[-1], key)[1]}）")
                    v, err = _build(kind, dim, key)
                    if err:
                        return None, err
                    out = fn(v, **kwargs)
            extract = adapter.get("extract")
            if extract and isinstance(out, dict) and extract in out:
                out = out[extract]
            t = self._to_float_tensor(out)
            if t is not None and t.numel() > 0:
                return t, None
            return None, f"adapter 输出无法提取（{type(out).__name__}）"
        except Exception as e:  # noqa: BLE001 — L13 优雅降级
            return None, f"{type(e).__name__}: {e}"

    # [P168] 前向探测组已提取到 brain_train_forward_mixin.py

    # ── 全脑分批训练驱动器（非新建训练框架，L16） ──

    def _probe_all_forward(self) -> None:
        """训练前全量探测：确定 forward 成功组件（参与训练集合）+ 缓存 recipe

        目的：optimizer 只覆盖参与训练组件（控制参数规模/内存），
        训练循环内所有 forward 走 recipe 快速路径（不重复探测）。

        P1-1（PGO 类比）：探测前先恢复本地 recipe 缓存（跨会话复用），
        探测后保存缓存——二次启动跳过重复探测（耗时 ↓50%+）。
        """
        # P1-1 接线：恢复探测 recipe 缓存（补丁模块 exec_optimizer.ProbeCache）
        try:
            from common.L2_0_tools.training.exec_optimizer import ProbeCache
            cache = ProbeCache()
            restored = cache.restore(self._forward_recipe, self._components)
            if restored:
                logger.info("探测 recipe 缓存复用: %d 条（跳过重复探测，P1-1）", restored)
        except Exception as e:  # noqa: BLE001 — 缓存不可用降级全量探测
            logger.debug("探测缓存恢复跳过: %s", e)
            cache = None

        self._forward_ok.clear()
        self._self_train_ok.clear()
        for name in self._components:
            # [2026-08-27 B 模式自训练] adapter.train_method 声明 → 组件内部 backward 自训练件
            # （世界模型 train_sensory_step 等）：不进 A 模式联合 loss 图，由 _drive_self_train 调度
            spec = self._specs.get(name, {}) or {}
            adapter = spec.get("adapter") or {}
            if adapter.get("train_method"):
                self._self_train_ok.add(name)
                continue
            # no_grad 探测：不建立 autograd 图（避免污染训练 backward）
            out, _ = self.try_forward(name, grad_enabled=False)
            if out is not None:
                self._forward_ok.add(name)

        # P1-1 接线：保存探测 recipe 缓存
        if cache is not None:
            try:
                cache.save(self._forward_recipe)
            except Exception as e:
                logger.warning("_probe_all_forward 操作失败: %s", e)
        logger.info("forward 探测完成: %d / %d 组件可参与训练",
                    len(self._forward_ok), len(self._components))

    def run_whole_brain(self,
                        steps_per_window: int = 200,
                        batch_size: int = 6,
                        lr: float = 1e-3,
                        log_interval: int = 50,
                        grad_clip: float = 1.0) -> Dict[str, Any]:
        """跨窗口分批训练：每个窗口驱动一批组件 forward→loss→backward→step

        说明（L16 兼容）：本驱动器不做 epoch/日志状态机/checkpoint 管理，
        仅对异构组件做基本梯度编排；L18 双保险（clip + clamp）在每次 step 前应用。

        返回训练报告（含梯度覆盖 V1 验收）。
        """
        import torch

        self._probe_all_forward()
        params = self._collect_participating_params()
        if not params:
            return {"ok": False, "error": "无可参与训练的参数（组件 forward 全部失败）"}

        batches = self.build_batches(batch_size=batch_size)
        if not batches:
            return {"ok": False, "error": "无可训练批次"}

        optimizer = torch.optim.Adam(params, lr=lr)
        losses: List[float] = []
        nan_steps = 0
        window_stats: List[Dict[str, Any]] = []
        total_steps = len(batches) * steps_per_window
        # 全程梯度覆盖集合（V1 分子/分母）
        self._covered_param_ids.clear()
        self._grad_reached_ids.clear()
        self._participating_ids = {id(p) for p in params}

        for window_idx, batch_names in enumerate(batches):
            win_ok: List[str] = []
            win_fail: Dict[str, str] = {}
            win_losses: List[float] = []
            for step in range(1, steps_per_window + 1):
                optimizer.zero_grad()
                # P0-2: 每步取真实数据批次（有数据源时），构建外部输入 + 来源标注
                external_map: Dict[str, Tuple[str, Any]] = {}
                if self._data_provider is not None:
                    try:
                        real_batch = self._data_provider()
                        if real_batch:
                            external_map = self._external_inputs_from_batch(real_batch)
                            self._last_batch_meta = {
                                "_source": real_batch.get("_source", "provider"),
                                "_simulated": bool(real_batch.get("_simulated", True)),
                            }
                    except Exception as e:  # noqa: BLE001 — [规则R] 数据源失败=unavailable，显式暴露
                        logger.warning(
                            "[规则R] 真实数据源取批次失败（unavailable，本窗口跳过训练）: %s", e)
                if not external_map:
                    # [规则R 2026-10-08] 无真实数据输入：不降级模拟、不无输入假装训练
                    # （能运行+无效果=假，训练指标失真）；显式暴露并跳过该窗口。
                    # 模拟训练仅允许显式 provider（simulated_batch/push_mock_data）。
                    logger.warning(
                        "[规则R] 无真实数据输入：跳过本窗口训练（unavailable，不降级模拟）")
                    win_fail.update({n: "no_real_input" for n in batch_names})
                    break
                loss, status = self.compute_batch_loss(batch_names, external_map=external_map)
                if loss is None:
                    # 本批全部 forward 失败 → 该窗口无梯度，跳过窗口
                    win_fail.update(status["fail"])
                    break
                win_ok = status["ok"]
                win_fail.update(status["fail"])
                if not math.isfinite(float(loss.item())):
                    nan_steps += 1
                    win_losses.append(float(loss.item()))
                    continue
                # [2026-08-27 B 模式自训练] 必须在 zero_grad 之后、step 之前驱动：
                # 组件内部 backward 填充梯度（世界模型等），随后与 A 模式梯度统一 step（不重复 backward）
                self._drive_self_train()
                loss.backward()
                # 全程梯度覆盖记录（V1：训练全程每个被触达参数至少一次非零梯度）
                for p in params:
                    if p.grad is not None:
                        self._grad_reached_ids.add(id(p))
                        if bool((p.grad != 0).any().item()):
                            self._covered_param_ids.add(id(p))
                # L18 双保险
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                for p in params:
                    if p.grad is not None and not p.grad.is_complex():
                        p.grad.clamp_(-1.0, 1.0)
                optimizer.step()
                win_losses.append(float(loss.item()))
            if win_losses:
                losses.extend(win_losses)
            window_stats.append({
                "window": window_idx,
                "components": batch_names,
                "ok": win_ok,
                "fail": win_fail,
                "steps_done": len(win_losses),
                "loss_avg": float(np.mean(win_losses)) if win_losses else None,
            })
            logger.info(
                "窗口 %d/%d: %d 组件成功 / %d 失败, loss=%.4f",
                window_idx + 1, len(batches), len(win_ok), len(win_fail),
                window_stats[-1]["loss_avg"] if window_stats[-1]["loss_avg"] else -1.0)

        # 梯度覆盖（V1）
        cover = self._gradient_coverage()
        report = self._build_report(losses, nan_steps, cover, total_steps,
                                    window_stats)
        return report

    # ── [2026-08-19 双链合一] 单步窗口训练（主训练引擎按间隔调度） ──

    def train_window_step(self, batch_size: int = 6, lr: float = 1e-3,
                          grad_clip: float = 1.0) -> Dict[str, Any]:
        """驱动当前窗口一步（forward→loss→backward→step），独立优化器跨步复用。

        设计（双链合一）：
          - 主训练引擎（run_unified_step）每 interval 步调用本方法，全脑 39 组件
            与主语言训练同循环但独立优化器——避免 1.9 亿参数进主优化器拖慢
            （补丁8-4 教训：CPU 每步 zero_grad/step 遍历开销过大）。
          - 窗口按序轮转（_window_cursor），一轮覆盖全部批次后循环。
          - 真实数据源优先（_data_provider）；[规则R 2026-10-08] 无真实数据 →
            显式 unavailable（跳过窗口），禁止自动降级 randn 模拟。
          - L18 双保险（clip + clamp，复数梯度跳过）在每次 step 前应用。

        [2026-08-21 统一训练图] 本方法复用 compute_window_loss（只算 loss）+
        独立 backward/step；merge_loss_into_main=true 时主引擎直接调
        compute_window_loss 把窗口 loss 并入主链同图（一次 backward），
        不再走本方法（避免同批参数被两个优化器各 step 一次）。

        返回: {ok, loss, ok_components, fail_components, window_idx, ...}
        """
        import torch
        r = self.compute_window_loss(batch_size=batch_size)
        if not r.get("ok") or r.get("loss") is None:
            return r
        loss = r["loss"]
        params = self._collect_participating_params()
        if not params:
            return {"ok": False, "error": "无可参与训练参数", "loss": None}
        if self._window_optimizer is None:
            self._window_optimizer = torch.optim.Adam(params, lr=lr)
        self._window_optimizer.zero_grad()
        # [2026-08-27 B 模式自训练] 必须在 zero_grad 之后、step 之前驱动：
        # 组件内部 backward 填充梯度（世界模型等），随后与 A 模式梯度统一 step（不重复 backward）
        self_train = self._drive_self_train()
        loss.backward()
        # 全程梯度覆盖记录（V1）
        for p in params:
            if p.grad is not None:
                self._grad_reached_ids.add(id(p))
                if bool((p.grad != 0).any().item()):
                    self._covered_param_ids.add(id(p))
        # L18 双保险（复数梯度跳过 clamp）
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        for p in params:
            if p.grad is not None and not p.grad.is_complex():
                p.grad.clamp_(-1.0, 1.0)
        self._window_optimizer.step()
        return {
            "ok": True,
            "loss": float(loss.item()),
            "window_idx": r.get("window_idx"),
            "ok_components": r.get("ok_components", []),
            "fail": r.get("fail", {}),
            "data_source": r.get("data_source"),
            "self_train": self_train,
        }

    def compute_window_loss(self, batch_size: int = 6) -> Dict[str, Any]:
        """[2026-08-21 统一训练图] 只计算当前窗口 loss（不 backward 不 step）。

        供主训练引擎（merge_loss_into_main=true）把窗口 loss 并入主链 e2e_loss
        同一张计算图一次 backward——38 组件与主链（语言/意识/世界模型）真统一。

        与 train_window_step 的差异：返回 loss 为带图张量（requires_grad），
        由调用方决定 backward/step（同图并入或独立路径）。

        返回: {ok, loss(张量), window_idx, ok_components, fail, data_source}
        """
        import math
        if not self._forward_ok:
            self._probe_all_forward()
        if not self._window_batches:
            self._window_batches = self.build_batches(batch_size=batch_size)
        if not self._window_batches:
            return {"ok": False, "error": "无可训练批次", "loss": None}
        batch_names = self._window_batches[self._window_cursor % len(self._window_batches)]
        self._window_cursor += 1

        # 真实数据源外部输入（每步取批，P0-2）
        external_map: Dict[str, Tuple[str, Any]] = {}
        if self._data_provider is not None:
            try:
                real_batch = self._data_provider()
                if real_batch:
                    external_map = self._external_inputs_from_batch(real_batch)
                    self._last_batch_meta = {
                        "_source": real_batch.get("_source", "provider"),
                        "_simulated": bool(real_batch.get("_simulated", True)),
                    }
            except Exception as e:  # noqa: BLE001 — [规则R] 数据源失败=unavailable，显式暴露
                logger.warning("[规则R] 真实数据源取批次失败（unavailable）: %s", e)
        if not external_map:
            # [规则R 2026-10-08] 无真实数据输入：不降级模拟、不无输入假装训练
            # （能运行+无效果=假，训练指标失真）；显式暴露并跳过本窗口
            logger.warning("[规则R] 无真实数据输入：本窗口 unavailable（不降级模拟）")
            return {"ok": False, "loss": None,
                    "error": "no_real_input（无真实数据源，拒绝降级模拟）", "fail": {}}
        loss, status = self.compute_batch_loss(batch_names, external_map=external_map)
        if loss is None:
            return {"ok": False, "loss": None, "error": "本窗口 forward 全失败",
                    "fail": status.get("fail", {})}
        if not math.isfinite(float(loss.item())):
            return {"ok": False, "loss": float(loss.item()),
                    "error": "loss 非有限（跳过 step）", "fail": {}}
        return {
            "ok": True,
            "loss": loss,
            "window_idx": self._window_cursor - 1,
            "ok_components": status.get("ok", []),
            "fail": status.get("fail", {}),
            "data_source": dict(self._last_batch_meta),
        }

    # [P168] 审计/报告组已提取到 brain_train_audit_mixin.py


__all__ = ["BrainTrainChain"]



