# -*- coding: utf-8 -*-
"""WholeBrainBusMixin — P910 全脑信息总线（引擎内 Mixin，P168）

背景（P910 §9）：
    现状 train_all_components_step 按"组件并行同构"调度——所有组件吃同一 batch，
    组件前向输出不跨 stage 传递（拓扑配置 information_flow.yaml 文档级存在、执行级零消费）。
    本 Mixin 在 WholeBrainTrainingEngine 内引入统一信息总线 whole_brain_bus：
      - 键集合 = bus_topology.yaml 各 stage output_fields 并集（配置驱动，代码零硬编码键名）；
      - tick 按 stages 顺序执行：每 stage 从 bus 读 input_fields、调挂载组件 train_step、
        把产出按 output_fields 写回 bus；
      - 映射层（过渡期双写兼容）：bus[canonical] 按 alias_map 回灌 batch[legacy]，
        仿 _feed_encoder_hidden 门控模式，kill switch 默认关。

合规：
  - P145：bus 是引擎内数据结构/Mixin，不新建独立模块/独立训练器；组件只实现
    TrainableComponent.train_step（返回 TrainStepResult），组件感知不到 bus。
  - P0-2：组件接口零改动；loss 带 grad_fn；缺失输入键按 P0-2 标准降级+告警。
  - P363：键名/stage 顺序/别名/权重全在 bus_topology.yaml 声明。
  - kill switch：bus_contract.enabled 默认 false → train_all_components_step 原路径零变化。

创建：2026-10-29，P910 专项（首次代码/配置落地；本线不重启生产、不拉训练实例）。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

import torch

_logger = logging.getLogger("WholeBrainBus")


class WholeBrainBusMixin:
    """全脑信息总线：拓扑序 tick 执行器 + bus 数据结构 + 映射层回灌。

    依赖主类持有：
      - self._trainable_components : Dict[name, component]（已有）
      - self.optimizer             : 统一优化器（已有，可选）
    不依赖任何组件感知 bus。
    """

    # 路由名（configs/model/cognitive/assembly/bus_topology.yaml 的自动扫描长名）
    _BUS_CFG_ROUTE = "model_cognitive_assembly_bus_topology"

    # ======================================================================
    # 配置读取（P363：一切拓扑/键名/别名/权重来自配置）
    # ======================================================================
    def _load_bus_contract(self) -> Dict[str, Any]:
        """加载 bus_topology.yaml 的 bus_contract 段；任何异常返回空 dict（零回归）。"""
        try:
            from common.L2_0_tools.config.config_router import (
                load_yaml_config, rescan_routes,
            )
            cfg = load_yaml_config(self._BUS_CFG_ROUTE, required=False)
            if not isinstance(cfg, dict) or not cfg:
                # 新文件可能在本进程启动后才落盘——热同步一次路由再读
                try:
                    rescan_routes()
                except Exception as e:  # noqa: BLE001
                    _logger.warning("_load_bus_contract 执行失败: %s", e)
                cfg = load_yaml_config(self._BUS_CFG_ROUTE, required=False)
            if isinstance(cfg, dict) and cfg:
                return cfg.get("bus_contract", {}) or {}
        except Exception as _e:  # noqa: BLE001 — L8 降级不影响训练
            _logger.debug("[P910-BUS] 拓扑配置加载降级: %s", str(_e)[:120])
        return {}

    def _bus_enabled(self) -> bool:
        """kill switch：默认 false（原路径零变化）。"""
        return bool(self._load_bus_contract().get("enabled", False))

    # ======================================================================
    # bus 数据结构：键集合 = output_fields 并集（配置驱动）
    # ======================================================================
    @staticmethod
    def _bus_key_union(stages: List[Dict[str, Any]]) -> List[str]:
        """各 stage output_fields 的有序并集（保持首次出现顺序，去重）。"""
        keys: List[str] = []
        for st in stages or []:
            for k in (st.get("output_fields") or []):
                if k and k not in keys:
                    keys.append(k)
        return keys

    def init_bus(self, batch: Dict[str, Any], stages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """初始化 bus：键集合=output_fields 并集；batch 已有的同名 canonical 键灌入 bus。"""
        keys = self._bus_key_union(stages)
        bus: Dict[str, Any] = {k: None for k in keys}
        for k in keys:
            v = batch.get(k)
            if v is not None:
                bus[k] = v
        _logger.info("[P910-BUS] bus 初始化键集合(%d)=%s", len(keys), keys)
        return bus

    # ======================================================================
    # 映射层（过渡期双写兼容）：bus[canonical] -> batch[legacy]
    # ======================================================================
    @staticmethod
    def _eval_slice_view(src: torch.Tensor, expr: str) -> Any:
        """安全切片视图：仅识别 'NAME[:, :, :N]' 白名单表达式（禁止 eval 任意代码）。

        C3 裁决：spk_seq = spike_output[:, :, :32]（joint_batch_assembler:802 铁证）。
        """
        m = re.match(r"^\s*[A-Za-z_][\w]*\[\s*:?\s*,\s*:?\s*,\s*:?(\d+)\s*\]\s*$",
                     str(expr).strip())
        if m is not None and hasattr(src, "shape"):
            n = int(m.group(1))
            try:
                return src[:, :, :n]
            except Exception as e:  # noqa: BLE001 — 形状不符则原样返回
                _logger.warning("_eval_slice_view 执行失败: %s", e)
                return src
        return src

    def apply_bus_alias_map(self, batch: Dict[str, Any], bus: Dict[str, Any],
                            alias_map: Dict[str, Any]) -> Dict[str, Any]:
        """把 bus 中 canonical 键按 alias_map（legacy->canonical）回灌 batch。

        - 普通映射：batch[legacy] = bus[canonical]
        - 切片视图别名（值含 '[:, :, :N]'）：batch[legacy] = bus[canonical_src] 的切片。
        已存在且非 None 的 batch[legacy] 不覆盖（保护真实装配值）。
        """
        for legacy, canonical in (alias_map or {}).items():
            try:
                if isinstance(canonical, str) and "[" in canonical and "]" in canonical:
                    # 切片视图别名：canonical 形如 "spike_output[:, :, :32]"
                    src_name = canonical.split("[", 1)[0].strip()
                    src = bus.get(src_name)
                    if src is not None and batch.get(legacy) is None:
                        batch[legacy] = self._eval_slice_view(src, canonical)
                    continue
                val = bus.get(canonical)
                if val is not None and batch.get(legacy) is None:
                    batch[legacy] = val
            except Exception as _e:  # noqa: BLE001 — 单个别名失败不阻断
                _logger.debug("[P910-BUS] 别名回灌失败 %s: %s", legacy, str(_e)[:80])
        return batch

    # ======================================================================
    # stage 级输入/输出收集
    # ======================================================================
    def _bus_materialize_inputs(self, batch: Dict[str, Any], bus: Dict[str, Any],
                                in_fields: List[str], sname: str) -> None:
        """从 bus 取本 stage input_fields 注入 batch；缺失键按 P0-2 降级+告警（不抛）。"""
        for f in in_fields or []:
            if batch.get(f) is None and bus.get(f) is not None:
                batch[f] = bus[f]
            elif batch.get(f) is None and bus.get(f) is None:
                _logger.warning(
                    "[P910-BUS] stage[%s] 缺输入字段=%s（P0-2 降级：该键留空，组件自行 None 降级）",
                    sname, f)

    def _bus_collect_outputs(self, bus: Dict[str, Any], batch: Dict[str, Any],
                             out_fields: List[str], sname: str) -> None:
        """组件跑完后：batch 中新出现的本 stage output_fields 写入 bus（供下游 stage 读）。"""
        for f in out_fields or []:
            v = batch.get(f)
            if v is not None:
                bus[f] = v

    # ======================================================================
    # 组件前向（统一 TrainableComponent 接口；P145：组件不自带 backward，引擎统一）
    # ======================================================================
    def _bus_forward_component(self, comp: Any, cid: str,
                               batch: Dict[str, Any], global_step: int
                               ) -> "tuple[Any, Dict[str, Any]]":
        """单组件前向：设备对齐 + train_step。

        返回 (TrainStepResult, fed_batch)——fed_batch 即组件实际就地操作的 dict
        （move_batch_to_device 可能返回新 dict）。调用方据此把组件就地写的键
        合并回外层 work_batch，保证跨 stage 数据流可见（P910 修复：此前局部重赋值
        致组件写入留在新 dict，work_batch/下游 stage 永远读不到）。
        失败返回 (None, batch)，不阻断拓扑链。
        """
        try:
            from common.L2_0_tools.hardware.device_role import (
                get_module_device, move_batch_to_device,
            )
            dev = get_module_device(comp)
            fed = move_batch_to_device(batch, dev) if dev is not None else batch
            tres = comp.train_step(fed, global_step)
            return tres, fed
        except Exception as _e:  # noqa: BLE001 — 单组件失败不阻断其余 stage
            _logger.warning("[P910-BUS] 组件 %s 前向失败: %s", cid, str(_e)[:120])
            return None, batch

    @staticmethod
    def _bus_merge_component_writes(work_batch: Dict[str, Any], fed_batch: Dict[str, Any],
                                    out_fields: List[str]) -> None:
        """把组件在 fed_batch（可能是设备侧新 dict）就地写的 out_fields 键合并回 work_batch。

        仅合并本 stage 声明的 output_fields（配置驱动，blast radius 受限）；
        work_batch 已有非 None 键不覆盖（保护上游真实装配值）。张量以引用合并，
        下游 stage 的 move_batch_to_device 会自行搬设备（不破坏设备处理路径）。
        """
        for f in out_fields or []:
            v = fed_batch.get(f)
            if v is not None and work_batch.get(f) is None:
                work_batch[f] = v

    @staticmethod
    def _bus_extract_loss(tres: Any) -> Optional[torch.Tensor]:
        """从 TrainStepResult 取主干 loss 张量（兼容 dict 返回）。要求带 grad_fn。"""
        if tres is None:
            return None
        if hasattr(tres, "total_loss"):
            try:
                return tres.total_loss()
            except Exception as e:  # noqa: BLE001
                _logger.warning("_bus_extract_loss 执行失败: %s", e)
                return None
        if isinstance(tres, dict):
            return tres.get("loss")
        return None

    @staticmethod
    def _bus_auxiliary_losses(tres: Any) -> Dict[str, Any]:
        """从 TrainStepResult 取 auxiliary_losses（兼容 dict 返回）。"""
        if tres is None:
            return {}
        aux = getattr(tres, "auxiliary_losses", None)
        if isinstance(aux, dict):
            return aux
        if isinstance(tres, dict):
            v = tres.get("metrics")
            if isinstance(v, dict):
                return {k: vv for k, vv in v.items()
                        if torch.is_tensor(vv) and k != "loss"}
        return {}

    # ======================================================================
    # 统一优化器惰性接线（P910 接线修复：0 参数组根因）
    # ======================================================================
    def _ensure_bus_unified_optimizer(self) -> None:
        """[P910 接线] bus tick 前惰性确保统一优化器覆盖全量可训练组件。

        根因：run_bus_topological_tick 读 self.optimizer 做统一 backward/step，但该路径
        从不构建优化器——WholeBrainTrainingEngine MRO 虽含 UnifiedOptimizerMixin，
        却无人在 bus tick 前调 register_group_from_config/build_unified_optimizer，
        导致 self.optimizer=None → backward 永不触发（训练空转）。

        修复：复用 P361/P711 既有机制（UnifiedOptimizerMixin.register_group_from_config
        + build_unified_optimizer），把 self._trainable_components 全量组件参数入组，
        构建单一 AdamW 赋给 self.optimizer。不新建独立优化器/独立 backward（P145：
        统一计算图内一次 zero_grad/backward/step）。

        幂等：self.optimizer 已存在（生产路径经 P711 构建）则直接返回，零回归。
        L8：构建失败仅 warning 降级，不阻断 tick（退化为不 backward）。
        """
        if getattr(self, "optimizer", None) is not None:
            return
        try:
            comps = getattr(self, "_trainable_components", {}) or {}
            n_reg = 0
            for cid, comp in comps.items():
                if comp is None:
                    continue
                try:
                    if self.register_group_from_config(cid, comp):
                        n_reg += 1
                except Exception as _ge:  # noqa: BLE001 — 单组件入组失败降级
                    _logger.debug("[P910-BUS] 组件 %s 入组失败(降级): %s", cid, str(_ge)[:80])
            opt = self.build_unified_optimizer()
            if opt is not None:
                self.optimizer = opt
                try:
                    stats = self.get_optimizer_stats()
                    _logger.info(
                        "[P910-BUS] 统一优化器已接线: %d 组 / %d 参数 (覆盖 %d 组件)",
                        stats.get("num_groups", n_reg),
                        stats.get("total_params", -1), n_reg)
                except Exception as e:  # noqa: BLE001
                    _logger.warning("_ensure_bus_unified_optimizer 执行失败: %s", e)
                    _logger.info("[P910-BUS] 统一优化器已接线: %d 组件入组", n_reg)
            else:
                _logger.warning("[P910-BUS] 统一优化器构建返回 None（%d 组件入组后仍空）", n_reg)
        except Exception as _e:  # noqa: BLE001 — 惰性构建失败不阻断 tick
            _logger.warning("[P910-BUS] 统一优化器惰性构建失败(降级不阻断): %s", str(_e)[:120])

    # ======================================================================
    # 拓扑序 tick 执行器（kill switch=true 时由 train_all_components_step 转入）
    # ======================================================================
    def run_bus_topological_tick(self, batch: Dict[str, Any],
                                 global_step: int) -> Dict[str, Any]:
        """按 bus_topology.stages 顺序执行全链：bus 取数 → 组件 train_step → 写 bus。

        loss 链：
          - 主干 loss = loss.main_stage 指定 stage（action）组件 loss，按执行序 backward 贯通；
          - 辅助 loss = 各 stage 组件 auxiliary_losses 按 loss.auxiliary_weights 加权聚合；
          - 一次 optimizer.zero_grad()/backward()/step()（统一计算图，P145）。
        """
        contract = self._load_bus_contract()
        stages: List[Dict[str, Any]] = contract.get("stages", []) or []
        alias_map: Dict[str, Any] = contract.get("alias_map", {}) or {}
        loss_cfg: Dict[str, Any] = contract.get("loss", {}) or {}
        main_stage: str = loss_cfg.get("main_stage", "action")
        aux_weights: Dict[str, float] = loss_cfg.get("auxiliary_weights", {}) or {}

        if not stages:
            _logger.warning("[P910-BUS] 拓扑 stages 为空——tick 空跑返回")
            return {"stage_order": [], "bus_keys": [], "empty_topology": True}

        # 1) 建 bus + 映射层首次回灌
        bus = self.init_bus(batch, stages)
        work_batch: Dict[str, Any] = dict(batch)
        self.apply_bus_alias_map(work_batch, bus, alias_map)

        stage_order: List[str] = []
        per_stage: Dict[str, Any] = {}
        main_loss: Optional[torch.Tensor] = None
        aux_terms: List[str] = []
        all_active_losses: List[torch.Tensor] = []

        for stage in stages:
            sname = stage.get("stage", "?")
            comp_ids: List[str] = stage.get("components", []) or []
            in_fields: List[str] = stage.get("input_fields", []) or []
            out_fields: List[str] = stage.get("output_fields", []) or []
            stage_order.append(sname)
            _logger.info(
                "[P910-BUS] ▶ stage[%d/%d]=%s comps=%d in=%s out=%s",
                len(stage_order), len(stages), sname, len(comp_ids),
                in_fields, out_fields)

            # 2) 本 stage 输入：bus→batch（缺失降级告警）
            self._bus_materialize_inputs(work_batch, bus, in_fields, sname)

            stage_losses: List[torch.Tensor] = []
            active: List[str] = []
            for cid in comp_ids:
                comp = getattr(self, "_trainable_components", {}).get(cid)
                if comp is None:
                    _logger.warning("[P910-BUS] stage[%s] 组件未注册:%s 跳过", sname, cid)
                    continue
                tres, fed_batch = self._bus_forward_component(comp, cid, work_batch, global_step)
                lt = self._bus_extract_loss(tres)
                if lt is not None:
                    stage_losses.append(lt)
                    all_active_losses.append(lt)
                    active.append(cid)
                # 辅助 loss 聚合加权
                for aname, aval in self._bus_auxiliary_losses(tres).items():
                    w = float(aux_weights.get(aname, 0.0) or 0.0)
                    if w > 0 and torch.is_tensor(aval):
                        bus.setdefault("_aux_accum", []).append((w, aval))
                        aux_terms.append(aname)
                # 3a) 组件就地写（可能在设备侧新 dict）合并回 work_batch
                self._bus_merge_component_writes(work_batch, fed_batch, out_fields)
                # 3b) 输出收集：work_batch 现已含组件写入的 out_fields → 写 bus
                self._bus_collect_outputs(bus, work_batch, out_fields, sname)

            per_stage[sname] = {"components": comp_ids, "active": active,
                                "n_loss": len(stage_losses)}

            # 主干 loss = main_stage 末个组件 loss（按执行序贯通）
            if sname == main_stage and stage_losses:
                main_loss = stage_losses[-1]

            # 4) 本 stage 产物回灌下游可见（映射层）
            self.apply_bus_alias_map(work_batch, bus, alias_map)

        # 5) 聚合：total = main_loss(action) + Σ weight·aux；带 grad_fn 才反传（P0-2）
        # [P910 接线] main_stage 空（部分装配未挂 action 组件）时，回退聚合全部 active
        #   stage loss——避免切片空转；全量装配 main_loss 非空时此分支不触发，生产零变化。
        total = main_loss
        if total is None and all_active_losses:
            total = all_active_losses[0]
            for _lt in all_active_losses[1:]:
                total = total + _lt
        for w, aval in (bus.pop("_aux_accum", []) or []):
            total = aval if total is None else total + w * aval
        # [P910 接线] 统一优化器惰性构建（幂等；self.optimizer 已存在则零操作）
        self._ensure_bus_unified_optimizer()
        backed = False
        if total is not None and getattr(total, "grad_fn", None) is not None:
            opt = getattr(self, "optimizer", None)
            if opt is not None:
                opt.zero_grad()
                total.backward()
                opt.step()
                backed = True
            else:
                _logger.debug("[P910-BUS] 有 grad_fn loss 但 optimizer 仍 None（构建失败降级）")
        else:
            _logger.debug("[P910-BUS] 无带 grad_fn 的主干 loss（v1 过渡态组件未产 bus 输出）")

        report = {
            "stage_order": stage_order,
            "bus_keys": sorted([k for k in bus.keys() if not k.startswith("_")]),
            "main_stage": main_stage,
            "main_loss": float(main_loss.item()) if torch.is_tensor(main_loss) else None,
            "backward": backed,
            "aux_terms": aux_terms,
            "per_stage": per_stage,
        }
        _logger.info(
            "[P910-BUS] ◀ tick 完成 order=%s main_loss=%s backward=%s aux=%d",
            stage_order, report["main_loss"], backed, len(aux_terms))
        return report
