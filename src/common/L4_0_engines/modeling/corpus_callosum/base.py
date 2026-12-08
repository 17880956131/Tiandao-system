# -*- coding: utf-8 -*-
"""
胼胝体核心 — 模型间通讯桥梁

CorpusCallosum 是模型间通讯的核心，借鉴大脑胼胝体连接左右半球的机制：
- 管理所有纤维束（Tract）
- 管理参与通讯的半球（Hemisphere）
- 通过指定纤维束在半球间传递信息
- 在联合区整合多半球的信息

设计文档: docs/SYSTEM_TREE_ARCHITECTURE.md 第三章 3.3 节

胼胝体不是"总线"，而是"转换器+过滤器+整合器"：
1. 转换器：把左半球的表征转成右半球能理解的格式（纤维束的 encode/decode）
2. 过滤器：不是所有信息都传，只传相关的、重要的（门控机制）
3. 整合器：两边的信息合在一起，形成统一的认知（integrate 方法）

与圆桌协议的区别：
- 圆桌协议：C4 系统间通讯（平等协商）
- 胼胝体：模型间通讯（信息整合），粒度更细

用法:
    from common.L4_0_engines.modeling.corpus_callosum import CorpusCallosum

    cc = CorpusCallosum()
    cc.register_tract("visual", VisualTract())
    cc.register_hemisphere("left", left_hemi)
    cc.register_hemisphere("right", right_hemi)

    result = cc.transmit(
        source="right",
        target="left",
        data=visual_features,
        tract_name="visual",
    )

    integrated = cc.integrate(left_data, right_data)
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from common.L3_0_base import BaseModule, BaseSingleton

from .gating import GateController, TIMING_NOW
from .hemisphere import Hemisphere
from .tract import (
    DIRECTION_LEFT_TO_RIGHT,
    DIRECTION_RIGHT_TO_LEFT,
    Tract,
    create_standard_tracts,
)

logger = logging.getLogger(__name__)

# 标准半球名
LEFT_HEMISPHERE = "left"
RIGHT_HEMISPHERE = "right"


class CorpusCallosum(BaseModule, BaseSingleton):
    """胼胝体核心 — 模型间通讯桥梁

    职责:
    - 注册和管理纤维束
    - 注册和管理半球
    - 通过指定纤维束传递信息
    - 联合区信息整合

    使用 BaseSingleton 单例模式，全局只有一个胼胝体实例。

    用法:
        cc = CorpusCallosum()
        cc.register_tract("visual", VisualTract())
        result = cc.transmit("right", "left", data, "visual")
    """

    def __init__(self):
        # BaseSingleton 保证只初始化一次
        if getattr(self, "_cc_initialized", False):
            return
        self._cc_initialized = True

        # BaseModule 初始化（不传 name，避免覆盖单例状态）
        BaseModule.__init__(self, name="corpus_callosum")

        self._on_cc_init()

    def _on_cc_init(self) -> None:
        """胼胝体初始化（单例保证只执行一次）"""
        # 纤维束注册表: tract_name → Tract
        self._tracts: Dict[str, Tract] = {}

        # 半球注册表: hemisphere_name → Hemisphere
        self._hemispheres: Dict[str, Hemisphere] = {}

        # 门控控制器
        self._gate_controller: GateController = GateController()

        # 联合区整合器（用户可设置）
        self._integrator: Optional[Callable[[Any, Any], Any]] = None

        # 线程锁
        self._lock = threading.RLock()

        # 统计
        self._stats: Dict[str, int] = {
            "transmits": 0,
            "blocked": 0,
            "integrations": 0,
            "errors": 0,
        }

        # 自动注册 8 条标准纤维束
        standard_tracts = create_standard_tracts()
        for name, tract in standard_tracts.items():
            self._tracts[name] = tract

        logger.info(
            f"[胼胝体] 初始化完成，已加载 {len(self._tracts)} 条标准纤维束"
        )

    # ── 纤维束管理 ──────────────────────────────────────────

    def register_tract(self, name: str, tract: Tract) -> None:
        """注册一条纤维束

        Args:
            name: 纤维束名（如 "visual" / "auditory"）
            tract: 纤维束实例
        """
        with self._lock:
            if name in self._tracts:
                logger.warning(
                    f"[胼胝体] 纤维束 {name} 已存在，将被覆盖"
                )
            self._tracts[name] = tract
            logger.debug(f"[胼胝体] 注册纤维束: {name}")

    def unregister_tract(self, name: str) -> bool:
        """注销纤维束"""
        with self._lock:
            if name not in self._tracts:
                return False
            del self._tracts[name]
            logger.debug(f"[胼胝体] 注销纤维束: {name}")
            return True

    def get_tract(self, name: str) -> Optional[Tract]:
        """获取纤维束"""
        with self._lock:
            return self._tracts.get(name)

    def has_tract(self, name: str) -> bool:
        """检查是否存在指定的纤维束"""
        with self._lock:
            return name in self._tracts

    def list_tracts(self) -> List[str]:
        """列出所有已注册的纤维束名"""
        with self._lock:
            return list(self._tracts.keys())

    # ── 半球管理 ──────────────────────────────────────────

    def register_hemisphere(self, name: str, hemisphere: Hemisphere) -> Optional[Hemisphere]:
        """注册一个半球（幂等）

        [P494 修复] 幂等：同名已存在则保留现有实例并返回（不覆盖）。
        按细胞分化逻辑——先有基础结构（胼胝体本体），左右共建者（分工：
        lateralization / workflow_role / processor）在基础结构上分化；
        各处调用方复用现有半球施加各自设置，杜绝"谁后注册谁覆盖、丢失另一处设置"。

        Args:
            name: 半球名（建议使用 "left" / "right"）
            hemisphere: 半球实例（若同名已存在则忽略并返回现有）

        Returns:
            实际生效的半球实例（调用方应使用返回值继续施加设置）
        """
        with self._lock:
            if name in self._hemispheres:
                logger.debug(f"[胼胝体] 半球 {name} 已存在，幂等保留现有")
                return self._hemispheres[name]
            self._hemispheres[name] = hemisphere
            logger.debug(f"[胼胝体] 注册半球: {name}")
            return hemisphere

    def unregister_hemisphere(self, name: str) -> bool:
        """注销半球"""
        with self._lock:
            if name not in self._hemispheres:
                return False
            del self._hemispheres[name]
            return True

    def get_hemisphere(self, name: str) -> Optional[Hemisphere]:
        """获取半球"""
        with self._lock:
            return self._hemispheres.get(name)

    def list_hemispheres(self) -> List[str]:
        """列出所有已注册的半球名"""
        with self._lock:
            return list(self._hemispheres.keys())

    # ── 信息传递 ──────────────────────────────────────────

    def transmit(
        self,
        source: str,
        target: str,
        data: Any,
        tract_name: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """通过指定纤维束传递信息

        完整流程：
        1. 查找纤维束
        2. 检查源/目标半球
        3. 推断传递方向（基于 source/target）
        4. 执行门控判断
        5. 通过纤维束 forward 传递

        Args:
            source: 源半球名
            target: 目标半球名
            data: 待传递的数据
            tract_name: 使用的纤维束名
            context: 传递上下文（可含 priority/strength/timing）

        Returns:
            传递后的数据；若被门控拦截或失败，返回 None
        """
        ctx = context or {}

        with self._lock:
            # 查找纤维束
            tract = self._tracts.get(tract_name)
            if tract is None:
                logger.warning(
                    f"[胼胝体] 纤维束不存在: {tract_name}"
                )
                self._stats["errors"] += 1
                return None

            # 检查源半球
            source_hemi = self._hemispheres.get(source)
            if source_hemi is None:
                logger.warning(
                    f"[胼胝体] 源半球未注册: {source}"
                )
                self._stats["errors"] += 1
                return None

            # 检查目标半球
            target_hemi = self._hemispheres.get(target)
            if target_hemi is None:
                logger.warning(
                    f"[胼胝体] 目标半球未注册: {target}"
                )
                self._stats["errors"] += 1
                return None

            # 检查活跃状态
            if not source_hemi.is_active:
                logger.warning(
                    f"[胼胝体] 源半球 {source} 非活跃"
                )
                self._stats["blocked"] += 1
                return None
            if not target_hemi.is_active:
                logger.warning(
                    f"[胼胝体] 目标半球 {target} 非活跃"
                )
                self._stats["blocked"] += 1
                return None

            # 推断传递方向
            direction = self._infer_direction(source, target)
            if direction is None:
                logger.warning(
                    f"[胼胝体] 无法推断方向: {source} → {target}"
                )
                self._stats["errors"] += 1
                return None

            # 门控判断
            gate_result = self._gate_controller.evaluate(data, ctx)
            if not gate_result["should_transmit"]:
                logger.debug(
                    f"[胼胝体] 门控拦截: {tract_name} "
                    f"(strength={gate_result['strength']:.2f})"
                )
                self._stats["blocked"] += 1
                return None

            # 通过纤维束传递
            result = tract.forward(data, direction)

            if result is not None:
                # 记录统计
                source_hemi.record_transmit()
                target_hemi.record_receive()
                self._stats["transmits"] += 1
                logger.debug(
                    f"[胼胝体] 传递成功: {source} → {target} "
                    f"via {tract_name}"
                )
            else:
                self._stats["blocked"] += 1

            return result

    def _infer_direction(self, source: str, target: str) -> Optional[str]:
        """根据源/目标半球名推断传递方向

        约定：
        - "left" → "right"  : left_to_right
        - "right" → "left"  : right_to_left
        - 同名传递：left_to_right（同侧视为左）
        - 其他：按名字中是否含 "left"/"right" 推断
        """
        src = source.lower()
        tgt = target.lower()

        # 直接匹配
        if src == LEFT_HEMISPHERE and tgt == RIGHT_HEMISPHERE:
            return DIRECTION_LEFT_TO_RIGHT
        if src == RIGHT_HEMISPHERE and tgt == LEFT_HEMISPHERE:
            return DIRECTION_RIGHT_TO_LEFT

        # 模糊匹配
        src_is_left = "left" in src or "cognitive" in src
        tgt_is_right = "right" in tgt or "percept" in tgt
        if src_is_left and tgt_is_right:
            return DIRECTION_LEFT_TO_RIGHT

        src_is_right = "right" in src or "percept" in src
        tgt_is_left = "left" in tgt or "cognitive" in tgt
        if src_is_right and tgt_is_left:
            return DIRECTION_RIGHT_TO_LEFT

        # 默认视为左到右
        return DIRECTION_LEFT_TO_RIGHT

    # ── 联合区信息整合 ──────────────────────────────────────────

    def set_integrator(self, integrator: Callable[[Any, Any], Any]) -> None:
        """设置联合区整合器

        Args:
            integrator: 接受 (left_data, right_data)，返回整合结果的函数
        """
        self._integrator = integrator

    def integrate(self, left_data: Any, right_data: Any) -> Any:
        """联合区信息整合

        把左右半球的信息合在一起，形成统一的认知。
        若未设置整合器，使用默认策略：合并为字典。

        Args:
            left_data: 左半球（认知侧）的数据
            right_data: 右半球（感知侧）的数据

        Returns:
            整合后的结果
        """
        with self._lock:
            self._stats["integrations"] += 1

            if self._integrator is not None:
                try:
                    return self._integrator(left_data, right_data)
                except Exception as e:
                    logger.error(
                        f"[胼胝体] 整合器异常: {e}",
                        exc_info=True,
                    )
                    self._stats["errors"] += 1
                    return None

            # 默认整合策略：合并为字典
            return self._default_integrate(left_data, right_data)

    @staticmethod
    def _default_integrate(left_data: Any, right_data: Any) -> Dict[str, Any]:
        """默认整合策略：合并为字典

        把左右数据封装进 {"left": ..., "right": ...} 字典。
        """
        return {
            "left": left_data,
            "right": right_data,
            "integrated": True,
        }

    # ── 门控配置 ──────────────────────────────────────────

    @property
    def gate_controller(self) -> GateController:
        """获取门控控制器（用于配置阈值/默认时序）"""
        return self._gate_controller

    # ── 状态查询 ──────────────────────────────────────────

    @property
    def stats(self) -> Dict[str, int]:
        """获取胼胝体统计信息"""
        return dict(self._stats)

    def get_status(self) -> Dict[str, Any]:
        """获取胼胝体完整状态"""
        with self._lock:
            return {
                "tracts": {
                    name: {
                        "direction": tract.direction,
                        "gate_enabled": tract.gate_enabled,
                        "stats": tract.stats,
                    }
                    for name, tract in self._tracts.items()
                },
                "hemispheres": {
                    name: {
                        "status": hemi.status.value,
                        "lateralization": hemi.lateralization,
                        "stats": hemi.stats,
                    }
                    for name, hemi in self._hemispheres.items()
                },
                "gate": self._gate_controller.stats,
                "stats": dict(self._stats),
            }

    def __repr__(self) -> str:
        return (
            f"CorpusCallosum(tracts={len(self._tracts)}, "
            f"hemispheres={len(self._hemispheres)})"
        )


# ── 全局入口 ──────────────────────────────────────────


def get_corpus_callosum() -> CorpusCallosum:
    """获取胼胝体单例"""
    return CorpusCallosum()

