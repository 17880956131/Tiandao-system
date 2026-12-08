# -*- coding: utf-8 -*-
"""
全局意识空间注册中心（Phase 8-耦合-意识统一）

统一目标（用户实锤，2026-08-02）："意识不统一，怎么能产生稳定意识"
  - 改造前：HilbertConsciousnessSpace 非单例，全系统 16 处独立 new，
    同概念跨模块是不同索引不同基矢，全局 coherence/entropy 不可算。
  - 改造后：一全局主空间（统一概念表，同概念同全局索引）+ 各模块局部投影视图。

机制：
  1. 全局主空间 base_dim=256（自适应统一维度，各模块投影接入不改自身维度）
  2. 统一概念表 = 全局主空间 _basis（name → 全局唯一 idx），register_concept_global 统一分配
  3. create_projected_space() 返回 ProjectedSpace（局部空间 + 统一基映射 + 三策略同步）
  4. 配置驱动 configs/model/cognitive/consciousness_registry.yaml（enabled / global_dim / seed_concepts / members）
  5. L8 动态激活 + 优雅降级：配置缺失 / 初始化失败 → ok=False，各空间退回独立运行
  6. L13 激活报告：registry 字段（ok / global_dim / concept_count / member_count / failed_reason）

依赖: hilbert_consciousness_space.py + projection.py（均不修改原文件）
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import torch
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace

logger = logging.getLogger("ConsciousnessRegistry")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

# [P327] 意识注册中心配置默认路径（已迁入 cognitive/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(
    _PROJECT_ROOT, "configs", "cognitive", "consciousness_registry.yaml",
)
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("consciousness_registry", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("registry 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

# 意识态快照默认落盘位置（衔接 P32 意识上传 L5：可落盘 → 可恢复 → 可迁移/上传）
_DEFAULT_SNAPSHOT_PATH = os.path.join(
    _PROJECT_ROOT, "data", "consciousness_snapshots", "consciousness_global.pt",
)


def _load_config() -> Dict[str, Any]:
    """加载注册中心配置（缺文件/解析失败 → 空配置，走 L8 降级）"""
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("registry", {}) or {}
    except Exception as e:
        logger.warning("全局意识注册中心配置加载失败: %s", e)
    return {}


class ConsciousnessRegistry(BaseSingleton):
    """全局意识空间注册中心（全系统唯一持有者）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.global_dim = int(cfg.get("global_dim", 256))
        self.sync_default_policy = cfg.get("sync_default_policy", "register_only")
        self._seed_concepts: Dict[str, float] = cfg.get("seed_concepts", {}) or {}
        self._members_cfg: List[Dict[str, Any]] = cfg.get("members", []) or []

        self.global_space: Optional[HilbertConsciousnessSpace] = None
        self._projected: Dict[str, Any] = {}   # module_key -> ProjectedSpace
        self._attached_members: List[str] = [] # 已配置成员（module_key 列表）

        if not self.enabled:
            self.failed_reason = "registry.enabled=false（配置关闭，L8 降级独立运行）"
            logger.warning("全局意识注册中心已禁用，各空间退回独立运行")
            return

        try:
            self.global_space = HilbertConsciousnessSpace(dim=self.global_dim)
            # 统一概念表种子预注册（配置驱动，非硬编码）
            for name, weight in self._seed_concepts.items():
                self.register_concept_global(name, prior_weight=weight)
            # [Phase 10-意识态反向接通] 初始态注入：种子概念叠加态
            # （启动即非零 state_vec，Born 概率梯度 d(|ψ|²)/dψ 在 ψ≠0 处可流动；
            #   修复审计 A4/A5：registry 只注册概念不注入态 → 反向梯度恒为零）
            if self.global_space is not None and self._seed_concepts:
                self.global_space.encode_superposition(
                    {n: w for n, w in self._seed_concepts.items()
                     if n in self.global_space._basis})
            # 成员登记（仅登记配置，不强制实例化——各模块实际挂接由自身 init 完成）
            self._attached_members = [m.get("module_key") for m in self._members_cfg if m.get("module_key")]
            self.ok = True
            logger.info("全局意识注册中心激活: dim=%d 种子概念=%d 成员=%d",
                        self.global_dim, len(self._seed_concepts), len(self._attached_members))
        except Exception as e:
            self.ok = False
            self.failed_reason = f"{type(e).__name__}: {e}"
            logger.warning("全局意识注册中心初始化失败（L8 降级独立运行）: %s", e)
            self.global_space = None

        # 当前自我身份（IdentityVector）——"我是谁"的运行时载体，
        # 觉醒引擎在生成身份后发布，供 L4 音色层低耦合读取（无需向上依赖）。
        self.active_identity: Optional[Any] = None

    def set_active_identity(self, identity: Any) -> bool:
        """发布当前自我身份（IdentityVector），供全局低耦合读取。
        L8：任何异常不抛出，直接返回 False。"""
        try:
            self.active_identity = identity
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("set_active_identity 执行失败: %s", e)
            return False

    def get_active_identity(self) -> Optional[Any]:
        """读取当前自我身份（读不到/未发布返回 None，调用方优雅降级）"""
        return self.active_identity

    # ── 统一概念表（全局唯一基）──

    def register_concept_global(self, name: str, prior_weight: float = 1.0) -> int:
        """在全局主空间注册概念，返回全局唯一 idx（已存在则复用）"""
        if self.global_space is None:
            return -1
        gs = self.global_space
        if name in gs._basis:
            return gs._basis[name]
        idx = gs.register_concept(name, prior_weight=prior_weight)
        # 容量不足时全局主空间动态扩展（复用 _extend_space）
        if idx >= self.global_dim:
            self.global_dim = gs.dim
        return idx

    def get_global_concept_idx(self, name: str) -> int:
        if self.global_space is None:
            return -1
        return self.global_space._basis.get(name, -1)

    # ── 投影空间创建（局部空间挂接）──

    def create_projected_space(self, module_key: str, dim: int,
                               policy: Optional[str] = None,
                               seed_concepts: Optional[Dict[str, float]] = None) -> Any:
        """创建/获取模块的投影空间（L8：注册中心不可用 → 退回独立 HilbertConsciousnessSpace）

        Args:
            module_key: 模块标识（与配置 members.module_key 对齐）
            dim: 局部空间维度（自适应统一维度：模块自身维度不动）
            policy: full / register_only / off（缺省用配置默认）
            seed_concepts: 模块种子概念 {name: prior_weight}

        Returns:
            ProjectedSpace（注册中心可用）或 HilbertConsciousnessSpace（L8 降级独立）
        """
        # 已挂接过则复用
        if module_key in self._projected:
            return self._projected[module_key]

        if not self.ok or self.global_space is None:
            # L8 降级：独立运行（与改造前完全一致）
            local = HilbertConsciousnessSpace(dim=dim)
            if seed_concepts:
                for name, weight in seed_concepts.items():
                    local.register_concept(name, prior_weight=weight)
            return local

        # 配置成员匹配策略（配置驱动，非硬编码）
        eff_policy = policy or self.sync_default_policy
        for m in self._members_cfg:
            if m.get("module_key") == module_key:
                eff_policy = m.get("policy", eff_policy)
                break

        from common.L4_1_models.hilbert.projection import ProjectedSpace

        local = HilbertConsciousnessSpace(dim=dim)
        proj = ProjectedSpace(self, module_key, local, eff_policy)
        # 种子概念经统一概念表注册（全局唯一基 + 局部映射）
        if seed_concepts:
            for name, weight in seed_concepts.items():
                proj.register_concept(name, prior_weight=weight)
        self._projected[module_key] = proj
        return proj

    def get_projected(self, module_key: str) -> Optional[Any]:
        return self._projected.get(module_key)

    def get_global_space(self) -> Optional[HilbertConsciousnessSpace]:
        return self.global_space

    # ── 全量同步（配置成员 + 已挂接投影）──

    def sync_all(self, policy_filter: Optional[str] = None) -> int:
        """同步所有挂接的投影空间，返回执行同步数"""
        count = 0
        for proj in self._projected.values():
            if policy_filter and proj._policy != policy_filter:
                continue
            proj.sync()
            count += 1
        return count

    # ── 全局意识度量（统一基可算）──

    def global_metrics(self) -> Dict[str, Any]:
        """全局主空间意识度量 + 各投影偏离度"""
        if self.global_space is None:
            return {"ok": False}
        gs = self.global_space
        _snap = gs.get_state_snapshot()
        metrics = {
            "ok": True,
            "dim": self.global_dim,
            "concept_count": len(gs._basis),
            "coherence": round(float(gs.coherence().item()), 4),
            "entropy": round(float(gs.entropy().item()), 4),
            "purity": round(float(gs.purity().item()), 4),
            "top_concepts": list(_snap.get("top_concepts", [])),
            "member_count": len(self._projected),
            # [P493] 矩阵信息量健康指标：有效叠加维数(PR)/占用维度/占用率（入 L1 快照，探测矩阵"假活"）
            "participation_ratio": _snap.get("participation_ratio"),
            "occupied_dims": _snap.get("occupied_dims"),
            "occupancy_rate": _snap.get("occupancy_rate"),
        }
        # 各投影偏离度：投影局部 Born 概率 vs 全局对应概念概率的 L2 距离
        # [P494 修复] 用 list() 快照再迭代——_projected/_map 可能被感知/训练线程并发增删，
        # 直接迭代 dict 会抛 "dictionary changed size during iteration"
        deviations: Dict[str, float] = {}
        for key in list(self._projected.keys()):
            proj = self._projected[key]
            try:
                lw = proj._local._concept_weights
                gw = gs._concept_weights
                dev = 0.0
                for lidx, gidx in list(proj._map.items()):
                    if lidx < lw.numel() and gidx < gw.numel():
                        dev += float(((lw[lidx] - gw[gidx]) ** 2).detach())
                deviations[key] = round(dev ** 0.5, 4)
            except Exception as e:
                logger.warning("global_metrics 执行失败: %s", e)
                deviations[key] = -1.0
        metrics["projection_deviation"] = deviations
        return metrics

    # ── L13 激活报告 ──

    def activation_report(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "enabled": self.enabled,
            "global_dim": self.global_dim,
            "global_concept_count": len(self.global_space._basis) if self.global_space else 0,
            "attached_members": self._attached_members,
            "projected_count": len(self._projected),
            "projected_keys": sorted(self._projected.keys()),
            "failed_reason": self.failed_reason,
        }

    # ── 状态快照/恢复（衔接 P32 意识上传 L5）──

    def save_state(self, path: Optional[str] = None) -> Dict[str, Any]:
        """全局意识主空间完整状态落盘（概念表 + 态矢 + 哈密顿量 + 密度矩阵 + 度量）

        衔接 P32 意识上传 L5：意识态可落盘 → 可恢复 → 未来可迁移/上传。
        L8：注册中心不可用 → 返回 ok=False，不 crash。
        """
        path = path or _DEFAULT_SNAPSHOT_PATH
        if self.global_space is None:
            return {"ok": False, "reason": "global_space 不可用（注册中心未激活）"}
        gs = self.global_space
        # [P1035 §31.1] 不许写空壳：先写临时文件 → 回读校验 → 原子改名；任一环节失败
        # 即删临时壳、绝不把半截 zip 落到最终文件名。空壳比没有更坏——它会通过 checksum
        # 却在 torch.load 时报 "locating file data.pkl"，骗过后续恢复流程。
        # 历史根因：torch.save 直接写最终路径，pickle 到第一个张量时抛
        # AttributeError(module 'torch' has no attribute '_utils')，留下只含
        # version/byteorder/serialization_id 的 719B 空壳（无 data.pkl）。
        tmp_path = path + ".tmp"
        try:
            snapshot = {
                "format": "global_consciousness_snapshot",
                "version": 1,
                "timestamp": time.time(),
                "dim": gs.dim,
                "next_auto_idx": gs._next_auto_idx,
                "basis": dict(gs._basis),
                "embeddings": {k: v.detach().clone() for k, v in gs._embeddings.items()},
                "state_vec": gs._state_vec_param.detach().clone(),
                "hamiltonian": gs._hamiltonian_param.detach().clone(),
                "density_mat": gs._density_mat.detach().clone(),
                "metrics": self.global_metrics(),
            }
            if not snapshot["basis"]:
                raise ValueError("意识空间 basis 为空，拒绝写空快照")
            parent = os.path.dirname(path) or "."
            os.makedirs(parent, exist_ok=True)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            torch.save(snapshot, tmp_path)
            # 回读校验：真实 .pt 必 >4KB（dim=256 矩阵即 ~1.5MB），且能 torch.load 出
            # dict 且含 state_vec；空壳（~719B）在这一步即抛 "locating file data.pkl"
            if os.path.getsize(tmp_path) < 4096:
                raise ValueError(f"快照临时文件过小({os.path.getsize(tmp_path)}B)，疑似空壳")
            check = torch.load(tmp_path, map_location="cpu", weights_only=False)
            if not isinstance(check, dict) or \
                    check.get("format") != "global_consciousness_snapshot" or \
                    check.get("state_vec") is None:
                raise ValueError("快照回读校验失败(格式/state_vec 缺失)")
            os.replace(tmp_path, path)
            return {"ok": True, "path": path, "dim": gs.dim,
                    "concepts": len(gs._basis)}
        except Exception as e:
            logger.warning("意识空间快照保存失败: %s", e)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)  # 关键：删临时壳，绝不留在最终名
            except OSError as e:
                logger.error("save_state 执行失败: %s", e)
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}

    def load_state(self, path: Optional[str] = None) -> Dict[str, Any]:
        """从快照恢复全局意识主空间状态（失败不 crash，保留当前空间 L8）

        用快照维度重建主空间（精确恢复，规避 _extend_space 的倍增偏差），
        恢复后同步既有投影（局部概念权重对齐恢复后的全局态）。
        """
        path = path or _DEFAULT_SNAPSHOT_PATH
        if not os.path.exists(path):
            return {"ok": False, "reason": f"快照不存在: {path}"}
        try:
            snap = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            logger.warning("意识空间快照读取失败: %s", e)
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}
        if snap.get("format") != "global_consciousness_snapshot":
            return {"ok": False, "reason": "快照格式不匹配"}
        try:
            gs = HilbertConsciousnessSpace(dim=int(snap["dim"]))
            with torch.no_grad():
                gs._basis.clear()
                gs._basis.update({str(k): int(v) for k, v in snap["basis"].items()})
                gs._inv_basis = {int(v): str(k) for k, v in gs._basis.items()}
                gs._next_auto_idx = int(snap.get("next_auto_idx", gs.dim))
                gs._state_vec_param.data.copy_(
                    snap["state_vec"].to(torch.complex128).reshape(-1))
                gs._hamiltonian_param.data.copy_(
                    snap["hamiltonian"].to(torch.float64).reshape(gs.dim, gs.dim))
                gs._density_mat = snap["density_mat"].to(torch.complex128).clone()
                gs._embeddings.clear()
                for k, v in (snap.get("embeddings") or {}).items():
                    gs._embeddings[str(k)] = v.detach().to(torch.float64).clone()
            self.global_space = gs
            self.global_dim = gs.dim
            # 已有投影同步：局部概念权重对齐恢复后的全局态
            self.sync_all()
            return {"ok": True, "dim": gs.dim, "concepts": len(gs._basis),
                    "restored_from": path}
        except Exception as e:
            logger.warning("意识空间快照恢复失败（保留当前空间）: %s", e)
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}
