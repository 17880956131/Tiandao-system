# -*- coding: utf-8 -*-
"""全脑脑区专家切片加载（P893）— Mixin 扩展 WeightHotSwitcher

将 weight_hot_switch 从"整世代装载"升级为"按脑区专家切片按需加载"：
只加载当前任务模式（task_mode）激活脑区对应的组件分片文件，未激活脑区
不加载（零内存驻留）。目标世代源 = orchestrator_unified（P879-13/P883
真实训练世代，g7-g14 在库；此前零消费端——weight_hot_switch generation
源指向 P684 旧路径，推理侧从未消费真实训练产物）。

设计（复用不重造，P363/P326）：
  - 配置驱动：brain_region_experts.yaml（component_region_map + task_mode_regions）
  - task_modes 权威源：dynamic_activation.yaml（9 任务模式）——本 mixin 只读
    brain_region_experts.yaml 中登记的脑区子集，不重复定义任务语义
  - 组件分片复用：P883 落盘格式（manifest.components + .pt/.part_*.pt），
    加载走 torch.load 单组件文件（不整世代栈驻留）
  - L8：任一组件加载失败/形状不匹配 → warning 跳过（保留旧权重，不 crash）
  - enabled=false 默认零回归（weight_hot_switch 保持整世代装载原行为）

适用：推理侧按任务模式热切换真实训练世代；训练路径不受影响。
"""
from __future__ import annotations

import glob
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("BrainRegionExpertMixin")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "common", "weights",
                                    "brain_region_experts.yaml")


class BrainRegionExpertMixin:
    """按脑区专家切片加载（Mixin）— 仅激活脑区组件加载，未激活零内存。

    依赖主类（WeightHotSwitcher）提供：
      - _abs_path(path) -> str
      - _apply_compatible(module, sd, source) -> int
    """

    # ── 配置加载（P327 配置路由优先，缺省降级文件路径） ──

    def _load_brain_region_config(self) -> Dict[str, Any]:
        """读取 brain_region_experts.yaml（L8：失败返回 {}，零回归）"""
        cfg_path = _DEFAULT_CONFIG_PATH
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("brain_region_experts", required=False)
            if routed:
                cfg_path = routed
        except Exception as e:  # noqa: BLE001 — 路由失败用缺省
            logger.debug("_load_brain_region_config 执行失败: %s", e)
        try:
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    import yaml
                    data = yaml.safe_load(f) or {}
                return data.get("brain_region_experts", {}) or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("脑区专家切片配置加载失败（零回归）: %s", e)
        return {}

    # ── 任务模式 → 组件文件子集 ────────────────────────────────────

    def _resolve_bre_task_mode(self, override: Optional[str] = None) -> str:
        """当前任务模式（配置指定或主类注入；缺省 language_generation）"""
        if override:
            return override
        bre_cfg = getattr(self, "_bre_config", {}) or {}
        default_mode = bre_cfg.get("default_task_mode", "language_generation")
        injected = getattr(self, "_bre_task_mode", None)
        return injected or default_mode

    def _bre_components_for_mode(self, task_mode: str,
                                 component_region_map: Dict[str, str],
                                 task_mode_regions: Dict[str, List[str]]) -> List[str]:
        """task_mode → 激活脑区 → 组件文件子集（未登记模式回退全量）

        语义（与 dynamic_activation 对齐）：
          - task_mode_regions 未含该模式 → 返回 None（主类回退整世代，L8 安全）
          - 组件未在映射表登记 → 视为全脑必需（保守加载，不丢权重）
        """
        regions = task_mode_regions.get(task_mode)
        if regions is None:
            return []  # 未登记模式 → 不按脑区过滤（主类回退整世代）
        region_set = set(regions)
        matched = [comp for comp, region in component_region_map.items()
                   if region in region_set]
        # 未登记脑区的组件（映射表外）保守加载，避免丢权重（L8 安全）
        registered = set(component_region_map.keys())
        # 由调用方传入完整清单后求差集——本函数仅按映射过滤
        return matched

    def _bre_missing_components(self, all_components: List[str],
                                mapped: List[str]) -> List[str]:
        """世代 manifest 中存在但映射表未登记的组件（保守必加载）"""
        return [c for c in all_components if c not in set(mapped)]

    # ── 加载：仅激活脑区组件文件 ──────────────────────────────────

    def _apply_brain_region(self, gen_dir: str, task_mode: str,
                            bridge: Any, core: Any, gs: Any) -> int:
        """从 orchestrator_unified 世代目录按脑区子集加载组件分片

        Args:
            gen_dir: 世代目录（如 data/weights/generations/orchestrator_unified/gen_14_full）
            task_mode: 任务模式名（language_generation / visual_understanding / ...）

        Returns:
            成功应用组件数（0 = 无可加载/全部失败）
        """
        bre_cfg = getattr(self, "_bre_config", {}) or {}
        comp_map = dict(bre_cfg.get("component_region_map", {}) or {})
        mode_regions = dict(bre_cfg.get("task_mode_regions", {}) or {})
        if not comp_map:
            logger.warning("脑区专家切片: 映射配置为空，跳过（零回归）")
            return 0

        # 读取世代 manifest（组件清单；L8 失败回退扫描目录）
        components: List[str] = []
        manifest_path = os.path.join(gen_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                components = list(manifest.get("components", []) or [])
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("脑区专家切片: manifest 读取失败，目录扫描兜底: %s", e)
        if not components:
            components = sorted(
                os.path.basename(p)
                for p in glob.glob(os.path.join(gen_dir, "*.pt")))
        if not components:
            logger.warning("脑区专家切片: 世代目录无组件文件 %s", gen_dir)
            return 0

        # 任务模式 → 激活组件子集；未登记模式回退全量（L8 安全）
        mapped = self._bre_components_for_mode(task_mode, comp_map, mode_regions)
        if not mapped and task_mode not in mode_regions:
            logger.info("脑区专家切片: 模式 %s 未登记，回退整世代加载", task_mode)
            mapped = components
        else:
            # 仅"manifest 有但 component_region_map 完全未登记"的组件保守必加载
            # （不丢权重）；已登记但本任务模式未选中的组件保持跳过（零内存驻留）。
            # [P893 R2] 基准由 mapped（模式过滤子集）改为映射表已登记集合，
            # 避免把同表其他模式未选中的组件误当"映射表外"补回全量。
            missing = self._bre_missing_components(components, list(comp_map.keys()))
            if missing:
                # [P893 R6] 由 debug 提到 info：这条是「映射表外组件是否真被保守加载」
                # 的唯一可观测证据（判据要求日志可见，debug 级在生产配置下不可见）。
                logger.info("脑区专家切片: 映射表外组件保守加载 %d 个: %s",
                            len(missing), missing[:5])
                mapped = mapped + missing

        loaded_ok = []
        skipped = []
        n = 0
        for comp in components:
            if comp not in mapped:
                continue  # 非激活脑区组件：不加载（零内存）
            # [P893 R4] manifest/映射表键=带 .pt 的文件名；磁盘拼接与 shard 键
            # 前缀剥离（{comp_base}/{k}）需不带后缀的组件名，仅在使用处 strip，
            # components/mapped/loaded_ok 集合仍保留带 .pt（互相匹配/审计一致）。
            comp_base = comp[:-3] if comp.endswith(".pt") else comp
            # 分片文件：{comp_base}.pt 或 {comp_base}.part_*.pt 集合（P883 格式）
            parts = sorted(glob.glob(os.path.join(gen_dir, f"{comp_base}.part_*.pt")))
            single = os.path.join(gen_dir, f"{comp_base}.pt")
            files = parts if parts else ([single] if os.path.isfile(single) else [])
            if not files:
                skipped.append(comp)
                continue
            # 合并分片 state_dict（键 = {comp}/{k}，与落盘一致）
            sd: Dict[str, torch.Tensor] = {}
            load_fail = False
            for pf in files:
                try:
                    part_sd = torch.load(pf, map_location="cpu", weights_only=True)
                    if isinstance(part_sd, dict):
                        sd.update(part_sd)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("脑区专家切片: 组件 %s 分片加载失败(跳过): %s",
                                   comp, e)
                    load_fail = True
                    break
            if load_fail or not sd:
                skipped.append(comp)
                continue
            # 按目标实例分派（four_head./matrix./gs. 前缀兼容 + 形状过滤）；
            # 传 comp_base（无 .pt）使 prefix=f"{comp_base}/" 匹配 shard 键。
            n += self._apply_bre_component(comp_base, sd, bridge, core, gs)
            loaded_ok.append(comp)

        if skipped:
            logger.warning("脑区专家切片: %d 组件跳过(加载失败/无分片): %s",
                           len(skipped), skipped[:5])
        if loaded_ok:
            logger.info("脑区专家切片: 模式 %s 已加载组件 %d 个: %s",
                        task_mode, len(loaded_ok), loaded_ok)
        return n

    def _bre_resolve_instance(self, comp: str) -> Any:
        """[P893 R5] 按组件名解析运行实例（本地注册表 → orchestrator 注册表）

        世代分片键格式为 `{comp}/{k}`（P883 落盘），剥离前缀后即为该组件的原生
        state_dict 键名；因此只要拿到同名组件实例就能直接 `_apply_compatible`，
        不再依赖 four_head./matrix./gs. 三种历史前缀。
        L8：任何一步取不到 → 返回 None，由调用方走旧三分支兜底。
        """
        base = comp[:-3] if comp.endswith(".pt") else comp
        dicts: List[Any] = []
        comps = getattr(self, "_trainable_components", None)
        if isinstance(comps, dict):
            dicts.append(comps)
        # 本 Mixin 的宿主是 WeightHotSwitcher（自身无组件注册表），
        # 训练组件注册表在 WholeBrainTrainingEngine；复用 :894 同款懒取单例（L8）。
        # [P1038-R4] 只读探查单例，不为读注册表而越期触发 trainer 构造（P907 后置语义）。
        try:
            from whole_brain.training import peek_whole_brain_trainer
            _t = peek_whole_brain_trainer()
            if _t is not None:
                tc = getattr(_t, "_trainable_components", None)
                if isinstance(tc, dict):
                    dicts.append(tc)
        except Exception as e:  # noqa: BLE001 — L8：取不到就走旧三分支
            logger.debug("脑区专家切片: 训练器注册表不可达: %s", e)
        for attr in ("_orchestrator", "_orch", "orchestrator"):
            orch = getattr(self, attr, None)
            if orch is None:
                continue
            for a2 in ("_components", "_trainable_components", "_registry"):
                d = getattr(orch, a2, None)
                if isinstance(d, dict):
                    dicts.append(d)
        for d in dicts:
            for key in (base, comp):
                if key in d:
                    inst = d[key]
                    # 包装型组件：取内层 nn.Module
                    if not hasattr(inst, "state_dict"):
                        inst = getattr(inst, "module", None) or inst
                    if hasattr(inst, "state_dict"):
                        return inst
        return None

    def _apply_bre_component(self, comp: str, sd: Dict[str, torch.Tensor],
                             bridge: Any, core: Any, gs: Any) -> int:
        """组件权重 → 运行实例（注册表同名直载优先 + four_head./matrix./gs. 兜底）

        世代键格式 = {comp}/{k}（P883 落盘）；加载时去掉 comp 前缀：
          [P893 R5] 优先按组件名解析运行实例（engine/orchestrator 注册表）→
                    `_apply_compatible`（形状过滤 + 设备迁移 + L8）
          兜底（实例未解析到时）：four_head.* → bridge._four_head（最优先）、
                    matrix.* → core、gs.* → 全局意识态
        均不命中 → 该组件 0 键（L8 不阻断，由调用方计入 skipped）。
        """
        n = 0
        # 剥离组件前缀
        prefix = f"{comp}/"
        stripped = {k[len(prefix):]: v for k, v in sd.items()
                    if k.startswith(prefix)}
        if not stripped:
            # 兼容无前缀键（直接组件名开头的旧格式）
            stripped = dict(sd)
        # [P893 R5] 主路径：同名实例直载（世代 {comp}/{k} 键由此真正落地）
        try:
            inst = self._bre_resolve_instance(comp)
            if inst is not None and stripped:
                n += self._apply_compatible(inst, stripped, f"bre:{comp}")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("脑区专家切片: 组件 %s 同名实例装载失败(转兜底): %s", comp, e)
        try:
            if bridge is not None and hasattr(bridge, "_four_head"):
                sd_fh = {k[len("four_head."):]: v for k, v in stripped.items()
                         if k.startswith("four_head.")}
                if sd_fh:
                    n += self._apply_compatible(bridge._four_head, sd_fh,
                                                f"brain_region:{comp}")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("脑区专家切片: 组件 %s 四头装载失败(跳过): %s", comp, e)
        try:
            if core is not None:
                sd_m = {k[len("matrix."):]: v for k, v in stripped.items()
                        if k.startswith("matrix.")}
                if sd_m:
                    n += self._apply_compatible(core, sd_m, f"brain_region:{comp}")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("脑区专家切片: 组件 %s 矩阵装载失败(跳过): %s", comp, e)
        try:
            if gs is not None:
                sd_g = {k[len("gs."):]: v for k, v in stripped.items()
                        if k.startswith("gs.")}
                if sd_g and hasattr(gs, "_state_vec_param"):
                    for k, v in sd_g.items():
                        if k == "state_vec" and hasattr(gs, "_state_vec_param"):
                            try:
                                _dev = gs._state_vec_param.device
                            except Exception as e:  # noqa: BLE001 — 兜底 cpu
                                logger.warning("_apply_bre_component 执行失败: %s", e)
                                _dev = torch.device("cpu")
                            _src = v
                            if hasattr(_src, "to") and _src.device != _dev:
                                _src = _src.to(_dev)
                            gs._state_vec_param.data.copy_(_src)
                            n += 1
                        elif k == "hamiltonian" and hasattr(gs, "_hamiltonian_param"):
                            try:
                                _dev = gs._hamiltonian_param.device
                            except Exception as e:  # noqa: BLE001 — 兜底 cpu
                                logger.warning("_apply_bre_component 执行失败: %s", e)
                                _dev = torch.device("cpu")
                            _src = v
                            if hasattr(_src, "to") and _src.device != _dev:
                                _src = _src.to(_dev)
                            gs._hamiltonian_param.data.copy_(_src)
                            n += 1
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("脑区专家切片: 组件 %s 全局态装载失败(跳过): %s", comp, e)
        return n

    # ── 主入口：被 WeightHotSwitcher._apply 分派调用 ────────────────────

    def _apply_brain_region_source(self, bridge: Any, core: Any,
                                   gs: Any) -> bool:
        """[P893] 按脑区专家切片源：orchestrator_unified 最新世代子集加载

        启用条件（全部满足才执行，否则 L8 返回 False 不阻断）：
          1. brain_region_experts.enabled=true（默认 false 零回归）
          2. generations_root 目录存在且含 gen_*_full 世代
          3. task_mode 解析成功
        未激活脑区组件不加载（零内存）；映射表外组件保守加载（不丢权重）。
        """
        bre_cfg = getattr(self, "_bre_config", {}) or {}
        if not bre_cfg.get("enabled", False):
            return False  # 默认关：不改变原行为（整世代装载）
        try:
            root_rel = str(bre_cfg.get(
                "generations_root",
                "data/weights/generations/orchestrator_unified"))
            root = self._abs_path(root_rel)
            gens = sorted(glob.glob(os.path.join(root, "gen_*_full")))
            if not gens:
                logger.warning("脑区专家切片: 世代目录为空 %s（跳过）", root)
                return False
            # [P893 R8] 跳过空世代：停机/崩溃会留下只有目录没有分片的空壳
            # （实测 gen_42_full：08:00 优雅停机打断落盘，目录建成但 0 个 .pt）。
            # 原逻辑无条件取字符串最大者，空壳会被当成"最新世代"→组件=0→承接落空。
            _nonempty = [g for g in gens
                         if glob.glob(os.path.join(g, "*.pt"))]
            if _nonempty:
                if len(_nonempty) < len(gens):
                    logger.warning(
                        "脑区专家切片: 跳过 %d 个空世代 %s",
                        len(gens) - len(_nonempty),
                        [os.path.basename(g) for g in gens
                         if g not in _nonempty])
                gens = _nonempty
            else:
                logger.warning(
                    "脑区专家切片: 所有世代目录均无组件文件 %s（跳过）", root)
                return False
            gen_dir = gens[-1]  # 最新非空世代
            task_mode = self._resolve_bre_task_mode()
            n = self._apply_brain_region(gen_dir, task_mode, bridge, core, gs)
            self._bre_last_apply = {
                "generation": os.path.basename(gen_dir),
                "task_mode": task_mode,
                "components_applied": n,
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            return n > 0
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("脑区专家切片: 源应用失败（保留旧权重）: %s", e)
            return False

    # ── 指纹：orchestrator_unified 世代目录版本监测 ──────────────────

    def _bre_source_fingerprint(self, root: str) -> Optional[tuple]:
        """世代目录指纹（最大世代号 + manifest mtime + 组件数）"""
        if not os.path.isdir(root):
            return None
        gens = sorted(glob.glob(os.path.join(root, "gen_*_full")))
        if not gens:
            return None
        # [P893 R8] 指纹同样跳过空世代，否则空壳目录的 mtime 变化会误判为"新世代"
        gens = [g for g in gens if glob.glob(os.path.join(g, "*.pt"))]
        if not gens:
            return None
        latest = gens[-1]
        try:
            with open(os.path.join(latest, "manifest.json"), "r",
                      encoding="utf-8") as f:
                manifest = json.load(f)
            gen_no = int(manifest.get("generation", 0) or 0)
            comps = len(manifest.get("components", []) or [])
        except Exception as e:  # noqa: BLE001
            logger.warning("_bre_source_fingerprint 执行失败: %s", e)
            gen_no = 0
            comps = 0
        st = os.stat(latest)
        return ("bre", gen_no, comps, round(st.st_mtime, 3))

    def get_brain_region_report(self) -> Dict[str, Any]:
        """L13 报告：脑区专家切片启用状态与最近加载信息"""
        bre_cfg = getattr(self, "_bre_config", {}) or {}
        return {
            "module": "BrainRegionExpertMixin (P893)",
            "enabled": bool(bre_cfg.get("enabled", False)),
            "generations_root": bre_cfg.get(
                "generations_root",
                "data/weights/generations/orchestrator_unified"),
            "default_task_mode": bre_cfg.get(
                "default_task_mode", "language_generation"),
            "task_mode_count": len(bre_cfg.get("task_mode_regions", {}) or {}),
            "component_region_count": len(
                bre_cfg.get("component_region_map", {}) or {}),
            "last_apply": getattr(self, "_bre_last_apply", None),
        }


__all__ = ["BrainRegionExpertMixin"]
