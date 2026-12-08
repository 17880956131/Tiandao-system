# -*- coding: utf-8 -*-
"""共享骨干接线 Mixin — SharedBackboneLinkMixin（P168 拆分，规则 G）

创建背景：
    whole_brain_component_mixin.py 已 1000+ 行（规则 G 旧文件硬约束），
    共享参数接线（_apply_shared_links）作为新功能域独立成 Mixin，
    主类 MRO 加继承，不在主文件直接加方法。

机制语义（先建后连）：
    第一遍：_register_trainable_components 照常把全部组件实例化入
    self._trainable_components（registry 遍历 + backfill + orchestrator 扫描）。
    第二遍：本 Mixin 的 _apply_shared_links 在全部组件入表后，按
    trainable_components.yaml 的 shared_modules / shared_from 声明做 setattr 接线：
        target.<属性> = source 实例（直接引用，不 new、不复制）。
    替换后 target 自建的旧骨干失去引用被 GC，稳态内存下降；
    两组件 .parameters() 都会含同一批 Parameter，统一优化器构建时按
    id(p)/data_ptr 去重（unified_optimizer_mixin seen 集，既有逻辑），
    Adam 状态一份、两路 backward 梯度累加到同一 p.grad（预期行为）。

配置 schema（trainable_components.yaml，系统↔模型训练编排层，P372）：
    - id: <target_id>
      enabled: true
      shared_modules:        # 属性级映射：键=target 属性, 值=source 组件 id
        encoder: jepa_world_model
      shared_from: <source_id>   # 可选：整骨干共享，目标属性由 shared_from_attr 指定（默认 encoder）

防御边界（L6 不许静默）：
    - target 未装配（不在 self._trainable_components）→ 声明休眠，INFO 记录跳过；
    - target 已装配但 source 缺失/未装配 → ValueError 显式报错；
    - target 无该属性 → ValueError 显式报错；
    - source 实例不是 nn.Module → ValueError 显式报错；
    - source 与 target 旧骨干 I/O 维度（visual_dim/embedding_dim 等）不一致
      → ValueError 显式报错（防止维度错配延迟到 forward 崩溃，boot 期暴露）。

合规边界（P145）：
    - 不改 TrainableComponent 接口 / train_step 签名；
    - 共享是装配层对实例外的 setattr，组件内部 forward 照常 self.encoder(x)；
    - 共享权重（Parameter/Module 实例）≠ 共享跨步中间张量（P0-2 红线不触碰）。

作者：豆包 Doubao · 子智能体 o_000E221SpjA
生成方式：AI 生成
生成模型：豆包（版本不可见，诚实约束）
生成日期：2026-10-16
工具来源：豆包
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import torch.nn as nn

_logger = logging.getLogger("WholeBrainTrainingEngine")


class SharedBackboneLinkMixin:
    """共享骨干接线 Mixin：装配后按配置声明做 target 属性 → source 实例的引用接线"""

    def _apply_shared_links(self) -> None:
        """先建后连：全部训练组件入表后，消费 trainable_components.yaml 共享声明。

        遍历配置里的 shared_modules / shared_from 声明，对每个 target 条目：
            1. target 未装配 → 声明休眠（P722 残留域），INFO 跳过；
            2. target 已装配 → 逐属性接线，source 缺失/目标无属性/source 非 nn.Module
               一律 ValueError 显式报错（L6，不静默跳过）。

        接线语义：target.<attr> = source 实例（nn.Module.__setattr__ 自动把子模块
        挂入 target._modules，旧骨干失引用 GC，不复制权重）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
        except Exception as _ce:  # noqa: BLE001
            _logger.warning("[共享参数] 配置路由不可用，跳过共享接线: %s", _ce)
            return

        try:
            cfg = load_yaml_config("trainable_components") or {}
        except Exception as _le:  # noqa: BLE001
            _logger.warning("[共享参数] trainable_components 读取失败，跳过共享接线: %s", _le)
            return

        comps: Dict[str, Any] = getattr(self, "_trainable_components", {}) or {}
        wired = []

        for entry in cfg.get("trainable_components", []) or []:
            if not isinstance(entry, dict):
                continue
            tid = entry.get("id")
            if not tid:
                continue
            tgt = comps.get(tid)
            if tgt is None:
                # target 未装配 → 声明休眠（不阻断启动；P722 装配治理域）
                _logger.info(
                    "[共享参数] target=%s 未在训练装配表中，共享声明休眠（跳过）", tid)
                continue

            links: Dict[str, str] = {}
            # 属性级映射：shared_modules: {目标属性: source_id}
            sm = entry.get("shared_modules") or {}
            if isinstance(sm, dict):
                links.update({str(k): str(v) for k, v in sm.items() if v})
            # 整骨干共享：shared_from: source_id（目标属性默认 encoder，可被 shared_from_attr 覆盖）
            sf = entry.get("shared_from")
            if sf:
                sf_attr = entry.get("shared_from_attr") or "encoder"
                links[str(sf_attr)] = str(sf)

            for attr, sid in links.items():
                src = comps.get(sid)
                if src is None:
                    raise ValueError(
                        f"[共享参数] 接线失败: target={tid} 已装配，但 source={sid} "
                        f"未在训练装配表中（共享声明不得指向未装配组件，L6 显式报错）")
                if not hasattr(tgt, attr):
                    raise ValueError(
                        f"[共享参数] 接线失败: target={tid} 无属性 '{attr}' "
                        f"（共享属性名与组件结构不符，L6 显式报错）")
                if not isinstance(src, nn.Module):
                    raise ValueError(
                        f"[共享参数] 接线失败: source={sid} 不是 nn.Module "
                        f"（只能共享 Parameter/Module 实例，L6 显式报错）")

                # [生产维度对齐守卫] source I/O 维度必须与 target 被替换属性的旧实例
                # 一致，否则维度错配延迟到 forward 崩溃（最坏分支）——boot 期显式暴露。
                self._check_shared_io_dim_compat(tid, attr, sid, tgt, src)

                setattr(tgt, attr, src)
                wired.append(f"{tid}.{attr} <- {sid}")

        if wired:
            _logger.info(
                "[共享参数] 共享骨干接线完成（先建后连）: %s", "; ".join(wired))

    @staticmethod
    def _check_shared_io_dim_compat(tid: str, attr: str, sid: str,
                                     tgt: nn.Module, src: nn.Module) -> None:
        """共享前 I/O 维度兼容守卫：source 与 target 被替换属性的旧实例比对维度属性。

        生产风险（收口审计实测反推，规则 Q）：
            v17 日志 jepa_encoder=149,376 参数 = JEPAEncoder(visual_dim=64,
            embedding_dim=128, hidden=[256,256])；脑区装配 brain_regions/jepa.yaml
            实例 = HierarchicalJEPAWorldModel(visual_dim=128, embedding_dim=128,
            action_dim=8)。两路维度体系不同源，直接 setattr 会让维度错配延迟到
            forward 崩溃（最坏分支）。
        守卫动作：
            以 target 旧骨干（下游 predictor/decoder 围绕它构建）为基准，比对
            visual_dim/embedding_dim 等 I/O 维度；不一致 → ValueError 显式报错，
            由外层 try 记 logger.exception（L6），target 保留自建旧骨干，零回归。
        兼容规则：
            旧属性不是 nn.Module（首次装配无基准）→ 跳过不阻断；
            source/旧实例未暴露同名维度属性 → 跳过（非 JEPA 族不阻断）。
        """
        old = getattr(tgt, attr, None)
        if not isinstance(old, nn.Module):
            return
        mism = []
        for dim_name in ("visual_dim", "embedding_dim", "input_dim", "output_dim", "hidden_dim"):
            s_v = getattr(src, dim_name, None)
            o_v = getattr(old, dim_name, None)
            if s_v is not None and o_v is not None and s_v != o_v:
                mism.append(f"{dim_name}: source={s_v} vs 旧骨干={o_v}")
        if mism:
            raise ValueError(
                f"[共享参数] 维度不匹配拒绝接线: target={tid}.{attr} <- source={sid}; "
                + "; ".join(mism)
                + "（替换后 forward 将维度崩溃，L6 显式报错；请对齐生产维度或调整共享声明）")
