# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 检查点加载Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含检查点加载相关的方法：
- _load_checkpoint: 加载检查点
- _load_training_checkpoints: 加载训练检查点
- _apply_ckpt_sd_to_regions: 应用检查点状态字典到脑区
- _load_separated_weights: 加载分离的权重
- _load_refined_weights: 加载精炼权重
- _load_cross_refs: 加载交叉引用
- _load_refined_state_dict: 加载精炼状态字典
- _match_and_load: 匹配并加载
- _try_load_state_dict: 尝试加载状态字典

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

# P411: 导入 path_canon，修复 NameError: name 'path_canon' is not defined
from common.L5_0_core.path_canon import path_canon
from common.L1_0_definitions.strict_init import handle_init_error

_logger = logging.getLogger(__name__)
# [P494 四十七→四十九轮] 检查点装载池已迁移到通用配置化装载池
#   common.L5_0_core.loading_pool.load_via_pool(pool_key="checkpoint")，
#   规则由 configs/common/infra/loading_pool.yaml 声明（P494 四十九轮）。


class CheckpointLoadingMixin:
    """检查点加载Mixin

    提供检查点加载相关的方法。
    依赖主类的以下实例变量和方法：
    - self._reg: 组件注册表
    - self._regions: 脑区字典
    - self._preload_report: 预加载报告
    - self._activation_status: 激活状态
    - 以及其他全脑模型相关的方法和属性
    """

    # ── [Phase B 全脑权重管道] 统一决策钩子（默认关零回归） ──

    def _pipeline_settings(self) -> Dict[str, Any]:
        """读取 weight_pipeline.yaml（惰性缓存，L8 回落默认关）。"""
        try:
            s = getattr(self, "_CheckpointLoadingMixin__pipeline_cfg", None)
            if s is None:
                from common.L2_0_tools.modeling.weights.pipeline.settings import (
                    load_weight_pipeline_config,
                )
                s = load_weight_pipeline_config()
                self._CheckpointLoadingMixin__pipeline_cfg = s
            return s
        except Exception as e:  # noqa: BLE001
            _logger.warning("_pipeline_settings 执行失败: %s", e)
            return {"enabled": False, "enforce": False, "brain_regions": {}}

    def _pipeline_maybe_decide(self, *, region_name: str, comp_name: str,
                               component: Any, payload: Any,
                               source_label: str) -> Optional[dict]:
        """统一决策钩子（设计 §3.3/§3.4）：所有权重必经的决策记账点。

        启用（weight_pipeline.yaml enabled=true）后，每组件加载前做一次
        meta 归一 + 当前签名采集 + 决策；结果记入 self._pipeline_report。

        返回：
          - None = 放行（未启用 / 决策为 load / keyed_l8 / remap_load /
            enforce=false）
          - 决策 dict = 应阻止该组件注入（仅 enabled+enforce 且
            action=cold_start → 该脑区种子冷启动语义）
        L8：任何决策失败不影响加载（默认关 → 现态逐位一致零回归）。
        """
        try:
            cfg = self._pipeline_settings()
            if not cfg.get("enabled"):
                return None
            region_cfg = (cfg.get("brain_regions", {}) or {}).get(
                region_name, {}) or {}
            fields = region_cfg.get("signature_fields") or []
            paths = region_cfg.get("attr_paths") or {}
            algo = str(region_cfg.get("algorithm_version", "") or "")
            from common.L2_0_tools.modeling.weights.pipeline.decision import (
                decide_load,
            )
            from common.L2_0_tools.modeling.weights.pipeline.meta import (
                normalize_meta,
            )
            from common.L2_0_tools.modeling.weights.pipeline.signature import (
                collect_region_signature,
            )
            meta = normalize_meta(payload)
            cur = collect_region_signature(
                region_name, component,
                arch_sig_fields=(fields or None),
                extra_attr_paths=(paths or None),
                algorithm_version=algo)
            decision = decide_load(meta, cur, allow_remap=True)
            enforce = bool(cfg.get("enforce", False))
            report = getattr(self, "_pipeline_report", None)
            if report is None:
                report = []
                self._pipeline_report = report
            report.append({
                "source": source_label, "region": region_name,
                "component": comp_name, "meta_version": meta.get("meta_version", 0),
                "action": decision["action"], "reason": decision["reason"],
                "enforce": enforce,
            })
            if enforce and decision["action"] == "cold_start":
                _logger.info("weight-pipeline enforce: 阻止 %s.%s 注入 (%s)",
                             region_name, comp_name, decision["reason"])
                return decision
            _logger.debug("weight-pipeline [%s] %s.%s → %s",
                          source_label, region_name, comp_name,
                          decision["action"])
            return None
        except Exception as e:  # noqa: BLE001 — L8 决策失败不影响加载
            _logger.debug("weight-pipeline 决策跳过(不影响加载): %s",
                          str(e)[:120])
            return None

    # ── [checkpoint 权重持久化专项] v3 检查点（format_version>=3）消费 ──
    # scripts/start.py::_save_training_checkpoint 产出的 v3 检查点不含
    # model_state_dict，权重存于 checkpoint["modules"]，key 为完整模块路径
    # （形如 system.self_evol_orch._brain_soul._assembler._regions.<region>
    #   .components.<comp>[.sub...]）。以下方法把路径解析回脑区/组件后注入，
    # 否则通用 key+shape 匹配恒为 0（v3 一度"存了但用不上"）。

    @staticmethod
    def _parse_region_comp_from_path(mod_path: str):
        """从 v3 模块路径解析 (region, comp)；解析失败返回 (None, None)。"""
        parts = str(mod_path).split(".")
        try:
            i = parts.index("_regions")
            region = parts[i + 1]
            j = parts.index("components", i + 1)
            comp = parts[j + 1]
            return region, comp
        except (ValueError, IndexError) as e:
            _logger.warning("_parse_region_comp_from_path 执行失败: %s", e)
            return None, None

    def _apply_v3_modules_to_regions(self, ckpt: dict, label: str = "") -> int:
        """消费 v3 检查点的 modules 段（{模块路径: state_dict}）。

        - 路径命中 ._regions.<region>.components.<comp> → 精确注入该组件
        - 非脑区路径（如 ...jepa_encoder）→ 按路径末段名匹配同名组件
        L8：无 modules / 单组件失败均不影响整体（无匹配返回 0，零回归）。
        """
        modules = ckpt.get("modules") if isinstance(ckpt, dict) else None
        if not isinstance(modules, dict):
            return 0
        total = 0
        for mod_path, sd in modules.items():
            if not isinstance(sd, dict) or not sd:
                continue
            region_name, comp_name = self._parse_region_comp_from_path(mod_path)
            if comp_name is not None:
                total += self._load_v3_sd_into_component(
                    sd, region_name, comp_name, ckpt, label)
                continue
            leaf = str(mod_path).split(".")[-1]
            for rn, region in self._regions.items():
                for cn, component in region.components.items():
                    if cn == leaf:
                        total += self._load_v3_sd_into_component(
                            sd, rn, cn, ckpt, label)
        return total

    def _load_v3_sd_into_component(self, sd: dict, region_name: str,
                                   comp_name: str, ckpt: dict,
                                   label: str) -> int:
        """把单个 v3 state_dict 按 key+shape 注入指定脑区组件。"""
        region = self._regions.get(region_name)
        if region is None:
            return 0
        component = region.components.get(comp_name)
        if component is None or not hasattr(component, "state_dict"):
            return 0
        try:
            comp_sd = component.state_dict()
            loaded_dict = {
                k: t for k, t in sd.items()
                if k in comp_sd and comp_sd[k].shape == t.shape
            }
            if not loaded_dict:
                return 0
            # [Phase B 全脑权重管道] 统一决策钩子（默认关零回归）
            if self._pipeline_maybe_decide(
                    region_name=region_name, comp_name=comp_name,
                    component=component, payload=ckpt,
                    source_label="Phase2.5c:" + label) is not None:
                return 0
            component.load_state_dict(loaded_dict, strict=False)
            return len(loaded_dict)
        except Exception as e:  # noqa: BLE001 — 单组件失败不影响整体
            _logger.debug("v3 权重加载跳过 %s.%s: %s",
                          region_name, comp_name, str(e)[:120])
            return 0

    def _load_checkpoint(self, load_heavy: bool = False) -> int:
        """Phase 2.5: 迭代叠加加载已训练检查点权重到全脑模型组件。

        实现"权重参数数据分离并迭代叠加加载"机制：
          - 权重与数据分离存储（检查点文件 vs 运行时状态）
          - 多个检查点按优先级迭代叠加（先轻后重，后者覆盖前者同名参数）
          - shape不匹配的参数自动跳过（兼容维度变更）
          - 大文件（>2GB）默认跳过，可通过 load_heavy=True 启用

        优先级顺序（轻→重，后加载的覆盖先加载的）：
          1. step_00000030.pt (411 MB) — 精简检查点，基础权重
          2. trunk_brain.pt  (1.3 GB) — 主脑干权重（797 参数）
          3. self_evolving/tiandao_main.pt (651 MB) — 自进化产出
          4. step_00000001.pt (6.4 GB) — 完整检查点（需 load_heavy=True）

        Args:
            load_heavy: 是否加载大文件检查点（>2GB）

        Returns:
            成功加载的参数总数（所有检查点累计）
        """
        import os

        # 检查点定义：(路径, 描述, state_dict提取器, 是否需要load_heavy)
        checkpoint_specs = [
            (
                path_canon.canonicalize("data/checkpoints/self.assembling.model/step_00000030.pt"),
                "精简基础权重",
                lambda ckpt: ckpt.get("model_state_dict", ckpt),
                False,
            ),
            (
                path_canon.canonicalize("data/checkpoints/trunk_brain.pt"),
                "主脑干权重",
                lambda ckpt: ckpt.get("trunk", ckpt.get("model_state_dict", ckpt)),
                False,
            ),
            (
                "data/self_evolving/tiandao_main.pt",
                "自进化主模型",
                lambda ckpt: ckpt.get("model_state_dict", ckpt),
                False,
            ),
            (
                path_canon.canonicalize("data/checkpoints/self.assembling.model/latest.pt"),
                "最新完整快照",
                lambda ckpt: ckpt.get("model_state_dict", ckpt),
                True,  # 6.4 GB，需显式启用
            ),
        ]

        # [B类清账] 修复 NameError: _cfg 仅在 __init__ 作用域存在，方法内未定义。
        # 改为从 self._config（__init__ 已加载）读取 brain_assembler 段，L8 缺省 2048。
        heavy_mb_threshold = (self._config or {}).get(
            "brain_assembler", {}).get("heavy_mb_threshold", 2048)  # 2 GB default, configurable
        total_loaded = 0
        loaded_checkpoints: list = []
        skipped_checkpoints: list = []

        for ckpt_path, desc, sd_extractor, is_heavy in checkpoint_specs:
            if not os.path.exists(ckpt_path):
                _logger.debug("检查点不存在 (%s): %s", desc, ckpt_path)
                continue

            # 大文件智能跳过
            file_size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
            if is_heavy or file_size_mb > heavy_mb_threshold:
                if not load_heavy:
                    skipped_checkpoints.append(
                        f"{desc}({file_size_mb:.0f}MB)"
                    )
                    continue

            try:
                # [P494 四十九轮] 配置化装载池：走通用 loading_pool（配置驱动，pool_key=checkpoint）
                from common.L5_0_core.loading_pool import load_via_pool
                ckpt = load_via_pool(
                    ckpt_path,
                    lambda _p: torch.load(_p, map_location="cpu", weights_only=True),
                    pool_key="checkpoint",
                )
            except Exception as e:  # noqa: BLE001
                handle_init_error("checkpoint_loading", e, logger=_logger)
                _logger.warning("检查点加载失败 (%s): %s", desc, e)
                continue

            # [checkpoint 权重持久化专项] v3（format_version>=3）：
            # 权重在 ckpt["modules"]（路径→state_dict），无 model_state_dict，
            # 通用 key+shape 匹配恒为 0 → 必须走路径解析分支。
            if int(ckpt.get("format_version", 0) or 0) >= 3 \
                    and isinstance(ckpt.get("modules"), dict):
                ckpt_loaded = self._apply_v3_modules_to_regions(ckpt, desc)
                _src_key_count = len(ckpt.get("modules", {}) or {})
            else:
                # 提取 state_dict
                sd = sd_extractor(ckpt)
                if not isinstance(sd, dict):
                    # 回退：尝试常见 key
                    for k in ("model_state_dict", "state_dict", "model", "weights"):
                        if k in ckpt and isinstance(ckpt[k], dict):
                            sd = ckpt[k]
                            break

                if not isinstance(sd, dict) or len(sd) < 3:
                    _logger.debug("检查点 %s 无可用的 state_dict（%d keys）", desc, len(sd) if isinstance(sd, dict) else 0)
                    continue

                _src_key_count = len(sd)
                # 迭代叠加：遍历所有脑区组件，按 key+shape 匹配加载
                ckpt_loaded = 0
                for region_name, region in self._regions.items():
                    for comp_name, component in region.components.items():
                        if not hasattr(component, "state_dict"):
                            continue
                        try:
                            comp_sd = component.state_dict()
                            matched = 0
                            loaded_dict = {}
                            for key, tensor in sd.items():
                                if key in comp_sd and comp_sd[key].shape == tensor.shape:
                                    loaded_dict[key] = tensor
                                    matched += 1
                            if matched > 0:
                                # [Phase B 全脑权重管道] 统一决策钩子（默认关零回归）：
                                # enforce+cold_start 时阻止注入（该组件种子冷启动）
                                if self._pipeline_maybe_decide(
                                        region_name=region_name, comp_name=comp_name,
                                        component=component, payload=ckpt,
                                        source_label="Phase2.5:" + desc) is not None:
                                    continue
                                # strict=False：允许组件有检查点中不存在的参数（新架构扩展）
                                component.load_state_dict(loaded_dict, strict=False)
                                ckpt_loaded += matched
                        except Exception as e:  # noqa: BLE001
                            handle_init_error("checkpoint_loading", e, logger=_logger)
                            _logger.debug("组件权重加载跳过 %s.%s: %s", region_name, comp_name, e)

            if ckpt_loaded > 0:
                step = ckpt.get("step", ckpt.get("global_step", "?"))
                loss = ckpt.get("loss", ckpt.get("train_loss", "?"))
                _logger.info(
                    "Phase2.5 [%s]: %s step=%s loss=%s, %d参数匹配",
                    desc, os.path.basename(ckpt_path), step, loss, ckpt_loaded,
                )
                loaded_checkpoints.append(f"{desc}({ckpt_loaded}参数)")
                total_loaded += ckpt_loaded
            else:
                _logger.debug("检查点 %s 无参数匹配当前组件（%d keys in ckpt）",
                             desc, _src_key_count)

        # 汇总日志
        if loaded_checkpoints:
            _logger.info(
                "Phase2.5 迭代叠加完成: %d检查点加载, 累计%d参数 [%s]",
                len(loaded_checkpoints), total_loaded,
                ", ".join(loaded_checkpoints),
            )
        if skipped_checkpoints:
            _logger.info(
                "Phase2.5 跳过大文件: %s (设置 load_heavy=True 启用)",
                ", ".join(skipped_checkpoints),
            )

        # [链路断联修复① 2026-08-19] 动态追加全脑组件训练产物源：
        #   cold_start/brain_train_chain 训练保存路径（data/checkpoints/cold_start/、
        #   data/checkpoints/whole_brain/）与上述硬编码清单零交集 → 训练权重
        #   永远加载不到（"训练了但权重用不上"实锤）。此处扫描训练产物目录，
        #   存在则作为附加加载源（后加载覆盖先加载 → 训练产物优先级最高）。
        #   L8：目录不存在/无产物 → 跳过，零回归。
        total_loaded += self._load_training_checkpoints()

        return total_loaded

    def _load_training_checkpoints(self) -> int:
        """[链路断联修复① 2026-08-19] 动态加载全脑组件训练产物。

        背景：cold_start/brain_train_chain 训练保存路径（data/checkpoints/cold_start/、
        data/checkpoints/whole_brain/）与 _load_checkpoint 硬编码清单零交集 →
        训练权重永远加载不到（"训练了但权重用不上"实锤，勘察交叉验证）。

        逻辑：
          - 扫描训练产物目录（配置驱动：configs/services/training/unified_training.yaml
            checkpoint_loader.training_outputs 段，可覆盖默认路径）
          - 目录存在 → 遍历 *.pt 作为附加加载源（后加载覆盖先加载 → 训练产物优先）
          - state_dict 提取：支持 cold_start 整包（{comp: {k: v}}）与
            brain_train_chain 分片（单文件单组件 state_dict）两种格式
          - 复用 _apply_ckpt_sd_to_regions 按 key+shape 匹配加载
        L8：目录不存在/无产物/加载异常 → 跳过不 crash（当前磁盘即无产物，零回归）。

        Returns:
            成功加载的参数总数（所有训练产物累计）
        """
        import os

        cfg_dirs = []
        # [断点#2 配置化接线 2026-09-10] 训练产物来源统一登记于
        # configs/services/training/unified_training.yaml → checkpoint_loader.training_outputs。
        # 读取优先级：self._config 显式段 > 统一训练配置登记段 > 兼容默认
        # （与 e2e 感知加载 _percept_search_dirs 同源，消除双消费端硬编码差异）。
        try:
            cfg = (self._config or {}).get("checkpoint_loader", {}).get(
                "training_outputs", [])
            if not cfg:
                cfg = (((self._config or {}).get("brain_assembler", {}) or {})
                       .get("checkpoint_loader", {}) or {}).get(
                    "training_outputs", [])
            if isinstance(cfg, list):
                cfg_dirs = [str(d) for d in cfg]
        except Exception as e:  # noqa: BLE001 — L8 配置缺失跳过
            _logger.error("_load_training_checkpoints 执行失败: %s", e)
            cfg_dirs = []
        if not cfg_dirs:
            # 回退到统一训练配置登记段（走 config_router，非硬编码）
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _data = load_yaml_config(
                    "services_training_unified_unified_training", required=False) or {}
                _tl = ((_data.get("checkpoint_loader", {}) or {})
                       .get("training_outputs", []))
                if isinstance(_tl, list):
                    cfg_dirs = [str(d) for d in _tl]
            except Exception as e:  # noqa: BLE001 — L8 读取失败回落兼容默认
                _logger.error("_load_training_checkpoints 执行失败: %s", e)
                cfg_dirs = []
        search_dirs = cfg_dirs or [
            path_canon.canonicalize("data/checkpoints/cold_start"),
            path_canon.canonicalize("data/checkpoints/whole_brain"),
        ]

        # [链路断联修复①b 2026-08-19] 从 ModelVersionRegistry 查询注册的训练
        # 产物路径（metadata.checkpoint_dir）——训练注册→推理发现闭环。
        try:
            from common.L4_1_models.base.registry.model_version_registry import (
                ModelVersionRegistry)
            _reg = ModelVersionRegistry()
            for rec in list(getattr(_reg, "_records", {}).values()):
                meta = getattr(rec, "metadata", {}) or {}
                cdir = meta.get("checkpoint_dir")
                if cdir and os.path.isdir(str(cdir)) \
                        and str(cdir) not in search_dirs:
                    search_dirs.append(str(cdir))
        except Exception as e:  # noqa: BLE001 — L8 注册表不可用跳过
            _logger.error("_load_training_checkpoints 执行失败: %s", e)

        total = 0
        for d in search_dirs:
            if not os.path.isdir(d):
                _logger.debug("训练产物目录不存在(跳过): %s", d)
                continue
            try:
                entries = sorted(os.listdir(d))
            except Exception as e:  # noqa: BLE001 — L8
                _logger.error("_load_training_checkpoints 执行失败: %s", e)
                _logger.warning("训练产物目录扫描失败(跳过): %s", d)
                continue
            files = [f for f in entries
                     if f.endswith(".pt") and not f.startswith(".")]
            # [P290 执行分片 2026-09-14] 分片目录（含 manifest.json）同样是训练
            # 产物源：超大单文件已迁移为 <stem>/ 无损分片目录，扁平 .pt 扫描
            # 看不见分片目录 → 需并列发现并回载（L8，零回归）。
            shard_dirs = [n for n in entries
                          if os.path.isdir(os.path.join(d, n))
                          and os.path.exists(
                              os.path.join(d, n, "manifest.json"))]
            if not files and not shard_dirs:
                continue
            _logger.info("Phase2.5b 训练产物源: %s (%d 文件, %d 分片目录)",
                         d, len(files), len(shard_dirs))
            for fname in files:
                path = os.path.join(d, fname)
                try:
                    ckpt = torch.load(path, map_location="cpu", weights_only=True)
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("训练产物加载失败(跳过) %s: %s", path, e)
                    continue
                loaded = self._apply_ckpt_sd_to_regions(ckpt, fname)
                total += loaded
                if loaded > 0:
                    _logger.info(
                        "Phase2.5b [%s]: %d参数匹配加载", fname, loaded)
            for sname in shard_dirs:
                spath = os.path.join(d, sname)
                try:
                    ckpt = self._read_shard_dir(spath)
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning(
                        "训练产物分片目录加载失败(跳过) %s: %s", spath, e)
                    continue
                loaded = self._apply_ckpt_sd_to_regions(ckpt, sname)
                total += loaded
                if loaded > 0:
                    _logger.info(
                        "Phase2.5b [%s/]: %d参数匹配加载", sname, loaded)
        return total

    def _read_shard_dir(self, path: str) -> dict:
        """[P290 执行分片 2026-09-14] 读分片目录（含 manifest.json）为统一结构。

        与 scripts/whole_brain_train.py::_read_ckpt 的分片分支同构，复用
        common.L2_0_tools.modeling.checkpoint.tensor_shard 回载原语：
        返回 {version, global_step, components:{name:{state,...}}, ...}。
        L8：单组件/optimizer 回载失败不阻塞整体。
        """
        import json
        import os

        mpath = os.path.join(path, "manifest.json")
        with open(mpath, encoding="utf-8") as f:
            man = json.load(f)
        try:
            from common.L2_0_tools.modeling.checkpoint import tensor_shard as ts
        except Exception as e:  # noqa: BLE001 — L8 回载原语不可用
            raise RuntimeError(f"tensor_shard 不可用: {e}")
        comps = {}
        for name, entry in (man.get("components") or {}).items():
            try:
                sd = ts.load_tensor_dict(path, entry.get("shards") or {})
            except Exception as _e:  # noqa: BLE001 — L8 单组件回载失败不阻塞
                _logger.warning("分片回载 %s 失败: %s", name, str(_e)[:80])
                sd = {}
            comps[name] = {"ok": entry.get("ok", True), "component": name,
                           "state": sd, "meta": entry.get("meta", {})}
        ckpt = {"version": man.get("version"),
                "global_step": man.get("global_step", 0),
                "timestamp": man.get("timestamp"),
                "n_components": man.get("n_components"),
                "components": comps}
        for k in ("quantized", "bits", "storage"):
            if man.get(k) is not None:
                ckpt[k] = man[k]
        opt = man.get("optimizer")
        if opt and opt.get("shards"):
            try:
                ckpt["optimizer"] = ts.load_object(path, opt["shards"])
            except Exception as _e:  # noqa: BLE001 — L8 optimizer 缺失不阻塞
                _logger.warning("optimizer 分片回载失败: %s", str(_e)[:80])
        return ckpt

    def _apply_ckpt_sd_to_regions(self, ckpt: dict, label: str = "") -> int:
        """把 checkpoint state_dict 按 key+shape 匹配加载到全脑区域组件。

        支持两种格式：
          - 扁平：{param_key: tensor}（brain_train_chain 分片单组件）
          - 嵌套：{comp_name: {param_key: tensor}}（cold_start 整包）
        复用 _load_checkpoint 的迭代叠加语义（strict=False，shape 不匹配跳过）。
        """
        total = 0

        def _match_sd(sd: dict) -> int:
            n = 0
            for region_name, region in self._regions.items():
                for comp_name, component in region.components.items():
                    if not hasattr(component, "state_dict"):
                        continue
                    try:
                        comp_sd = component.state_dict()
                        loaded_dict = {}
                        for key, tensor in sd.items():
                            if (key in comp_sd
                                    and comp_sd[key].shape == tensor.shape):
                                loaded_dict[key] = tensor
                        if loaded_dict:
                            # [Phase B 全脑权重管道] 统一决策钩子（默认关零回归）
                            if self._pipeline_maybe_decide(
                                    region_name=region_name, comp_name=comp_name,
                                    component=component, payload=ckpt,
                                    source_label="Phase2.5b:" + label) is not None:
                                continue
                            component.load_state_dict(loaded_dict, strict=False)
                            n += len(loaded_dict)
                    except Exception as e:  # noqa: BLE001 — 单组件失败不影响整体
                        _logger.warning("_match_sd 执行失败: %s", e)
                        continue
            return n

        if not isinstance(ckpt, dict):
            return 0
        # [checkpoint 权重持久化专项] v3（format_version>=3）：权重在 ckpt["modules"]
        # （路径→state_dict），meta 键（step/timestamp/...）非 dict 会让 nested 判定
        # 为 False 而误走扁平匹配 → 恒 0。此处前置路径解析分支（零回归）。
        if int(ckpt.get("format_version", 0) or 0) >= 3 \
                and isinstance(ckpt.get("modules"), dict):
            return self._apply_v3_modules_to_regions(ckpt, label)
        # [P290 执行分片 2026-09-14] 分片目录格式（wb_components_v2_sharded）：
        # 权重在各组件 ckpt["components"][name]["state"]，meta 键（version/
        # global_step/timestamp/...）非 dict 会让下方 nested 判定为 False 而
        # 误走扁平匹配 → 恒 0。此处前置分支（零回归，仅命中分片目录）。
        if ckpt.get("version") == "wb_components_v2_sharded" \
                and isinstance(ckpt.get("components"), dict):
            for _entry in ckpt["components"].values():
                _state = _entry.get("state") if isinstance(_entry, dict) else None
                if isinstance(_state, dict):
                    total += _match_sd(_state)
            return total
        # 嵌套格式（cold_start 整包）：顶层 key 是组件名
        nested = all(isinstance(v, dict) for v in ckpt.values())
        if nested:
            for comp_name, comp_sd in ckpt.items():
                if isinstance(comp_sd, dict):
                    total += _match_sd(comp_sd)
            return total
        # 扁平格式（分片单组件）
        return _match_sd(ckpt)

    def _load_separated_weights(self) -> int:
        """Phase 2.6: 从 weights/separated/ 加载四分离组件权重。
        遍历 data/weights/separated/<component_name>/weights.pt，
        按组件名匹配加载到已预加载的组件实例。

        同时扫描 weights/migrated/ 下的 .safetensors 迁移权重。

        Returns:
            成功加载的组件数量
        """
        import os

        separated_dir = path_canon.canonicalize("data/weights/separated")
        migrated_dir = path_canon.canonicalize("data/weights/migrated")
        total_components = 0

        # Step 1: 加载四分离权重（优先）
        if os.path.isdir(separated_dir):
            for comp_name in os.listdir(separated_dir):
                comp_dir = os.path.join(separated_dir, comp_name)
                if not os.path.isdir(comp_dir):
                    continue
                weight_path = os.path.join(comp_dir, "weights.pt")
                if not os.path.exists(weight_path):
                    continue

                try:
                    sd = torch.load(weight_path, map_location="cpu", weights_only=True)
                except Exception as e:  # noqa: BLE001
                    handle_init_error("checkpoint_loading", e, logger=_logger)
                    _logger.warning("分离权重加载失败 %s: %s", comp_name, e)
                    continue

                if not isinstance(sd, dict) or len(sd) < 1:
                    continue

                # 在所有脑区中查找同名组件
                matched = False
                for region_name, region in self._regions.items():
                    component = region.components.get(comp_name)
                    if component is None or not hasattr(component, "state_dict"):
                        continue
                    try:
                        comp_sd = component.state_dict()
                        matched_params = {}
                        for key, tensor in sd.items():
                            if key in comp_sd and comp_sd[key].shape == tensor.shape:
                                matched_params[key] = tensor
                        if matched_params:
                            component.load_state_dict(matched_params, strict=False)
                            total_components += 1
                            matched = True
                            _logger.info(
                                "Phase2.6 分离权重: %s ← %d参数",
                                comp_name, len(matched_params),
                            )
                            break
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("checkpoint_loading", e, logger=_logger)
                        _logger.debug("分离权重匹配失败 %s.%s: %s", region_name, comp_name, e)

                if not matched:
                    _logger.debug("分离权重 %s 无匹配组件", comp_name)

        # Step 2: 尝试加载 migrated/ 下的 safetensors 权重
        if os.path.isdir(migrated_dir) and total_components == 0:
            for fname in os.listdir(migrated_dir):
                if not fname.endswith(".safetensors"):
                    continue
                fpath = os.path.join(migrated_dir, fname)
                comp_name = fname.replace(".safetensors", "")
                try:
                    from safetensors.torch import load_file
                    sd = load_file(fpath)
                except ImportError as e:
                    _logger.debug("_load_separated_weights 执行失败: %s", e)
                    _logger.debug("safetensors 未安装，跳过 migrated 权重")
                    break
                except Exception as e:  # noqa: BLE001
                    handle_init_error("checkpoint_loading", e, logger=_logger)
                    _logger.debug("safetensors 加载失败 %s: %s", fname, e)
                    continue

                if not isinstance(sd, dict) or len(sd) < 1:
                    continue

                for region_name, region in self._regions.items():
                    for cn, component in region.components.items():
                        if not hasattr(component, "state_dict"):
                            continue
                        try:
                            comp_sd = component.state_dict()
                            matched_params = {}
                            for key, tensor in sd.items():
                                if key in comp_sd and comp_sd[key].shape == tensor.shape:
                                    matched_params[key] = tensor
                            if matched_params:
                                component.load_state_dict(matched_params, strict=False)
                                total_components += 1
                                _logger.info(
                                    "Phase2.6 migrated: %s → %s.%s (%d参数)",
                                    fname, region_name, cn, len(matched_params),
                                )
                        except Exception as e:  # noqa: BLE001
                            handle_init_error("checkpoint_loading", e, logger=_logger)
                            _logger.warning(
                                "load_checkpoint: %s.%s from %s failed: %s",
                                region_name, cn, fname, e,
                            )

        return total_components

    def _load_refined_weights(self) -> int:
        """Phase 2.5 主入口: 从 weights/refined/ 统一加载提炼后的权重。

        通过 weight_registry.yaml 的 cross_refs 联动信息精确匹配组件：
          - 读取 cross_refs.mappings 获取 [权重组件 → 目标组件 + 脑区] 映射
          - 精确匹配：组件名 + 脑区名 双重验证
          - inject 模式跳过（由 BrainSoul.inject_core() 注入）
          - 未注册组件回退到模糊匹配（向后兼容）

        Returns:
            成功加载的组件数量
        """
        import os

        refined_dir = path_canon.canonicalize("data/weights/refined")
        if not os.path.isdir(refined_dir):
            return 0

        # 加载跨文件联动映射
        cross_mappings = self._load_cross_refs()

        total_components = 0
        for comp_name in os.listdir(refined_dir):
            comp_dir = os.path.join(refined_dir, comp_name)
            if not os.path.isdir(comp_dir):
                continue

            # 加载权重数据
            sd = self._load_refined_state_dict(comp_dir)
            if sd is None:
                continue

            # 查找 cross_refs 映射
            mapping = cross_mappings.get(comp_name)
            loaded = False

            if mapping and mapping.get("match_mode") != "inject":
                # 精确匹配：使用 cross_refs 中的 target_component + target_brain_region
                target_comp = mapping.get("target_component", "")
                target_region = mapping.get("target_brain_region", "")
                loaded = self._match_and_load(
                    sd, comp_name, target_comp, target_region, "exact"
                )
                if loaded:
                    total_components += 1

            if not loaded:
                # 回退：模糊匹配（向后兼容未注册组件）
                for region_name, region in self._regions.items():
                    # 精确匹配组件名
                    component = region.components.get(comp_name)
                    if component is not None and hasattr(component, "state_dict"):
                        if self._try_load_state_dict(sd, component, region_name, comp_name, comp_name):
                            total_components += 1
                            loaded = True
                            break

            if not loaded:
                # 最终回退：遍历所有组件按 key+shape 匹配
                for region_name, region in self._regions.items():
                    for cn, component in region.components.items():
                        if not hasattr(component, "state_dict"):
                            continue
                        if self._try_load_state_dict(sd, component, region_name, cn, comp_name + "(模糊)"):
                            total_components += 1
                            loaded = True
                            break
                    if loaded:
                        break

        if total_components > 0:
            _logger.info("Phase2.5 refined 加载完成: %d 组件", total_components)
        return total_components

    def _load_cross_refs(self) -> dict:
        """从 weight_registry.yaml 加载跨文件联动映射

        Returns:
            {weight_component_name: {target_component, target_brain_region, match_mode, ...}}
        """
        try:
            import yaml
            # P327: 通过配置路由加载，不再硬编码路径
            config_path = "configs/common/weights/weight_registry.yaml"  # 降级用当前路径
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("weight_registry", required=False)
                if routed:
                    config_path = routed
            except Exception as e:  # noqa: BLE001
                handle_init_error("checkpoint_loading", e, logger=_logger)
                _logger.warning("_load_cross_refs 执行失败: %s", e)
            with open(config_path, "r", encoding="utf-8") as f:
                reg = yaml.safe_load(f) or {}
            cross_refs = reg.get("cross_refs", {})
            return cross_refs.get("mappings", {})
        except Exception as e:  # noqa: BLE001
            handle_init_error("checkpoint_loading", e, logger=_logger)
            _logger.warning("_load_cross_refs 执行失败: %s", e)
            return {}

    def _load_refined_state_dict(self, comp_dir: str) -> Optional[dict]:
        """从提炼目录加载 state_dict"""
        import os
        for fname in ("weights.pt", "weights.safetensors"):
            fpath = os.path.join(comp_dir, fname)
            if not os.path.exists(fpath):
                continue
            try:
                if fname.endswith(".safetensors"):
                    try:
                        from safetensors.torch import load_file
                        return load_file(fpath)
                    except ImportError as e:
                        _logger.debug("_load_refined_state_dict 执行失败: %s", e)
                        continue
                else:
                    return torch.load(fpath, map_location="cpu", weights_only=True)
            except Exception as e:  # noqa: BLE001
                handle_init_error("checkpoint_loading", e, logger=_logger)
                _logger.warning("提炼权重加载失败 %s: %s", fpath, e)
                continue
        return None

    def _match_and_load(self, sd: dict, weight_name: str,
                        target_comp: str, target_region: str,
                        mode: str) -> bool:
        """按 cross_refs 精确匹配并加载权重

        Args:
            sd: state_dict
            weight_name: 权重组件名（用于日志）
            target_comp: 目标组件名
            target_region: 目标脑区名
            mode: 匹配模式（exact / inject / fuzzy）

        Returns:
            是否成功加载
        """
        region = self._regions.get(target_region)
        if region is None:
            _logger.debug("cross_refs.%s: 脑区 %s 不存在", weight_name, target_region)
            return False

        component = region.components.get(target_comp)
        if component is None or not hasattr(component, "state_dict"):
            _logger.debug("cross_refs.%s: 组件 %s 不在脑区 %s 中",
                         weight_name, target_comp, target_region)
            return False

        return self._try_load_state_dict(sd, component, target_region, target_comp, weight_name)

    def _try_load_state_dict(self, sd: dict, component: Any,
                              region_name: str, comp_name: str,
                              source_label: str) -> bool:
        """尝试将 state_dict 加载到组件中（按 key+shape 匹配）

        Returns:
            是否成功加载至少一个参数
        """
        try:
            comp_sd = component.state_dict()
            matched = {}
            for key, tensor in sd.items():
                if key in comp_sd and comp_sd[key].shape == tensor.shape:
                    matched[key] = tensor
            if matched:
                component.load_state_dict(matched, strict=False)
                _logger.info(
                    "Phase2.5 refined: %s → %s.%s (%d参数)",
                    source_label, region_name, comp_name, len(matched),
                )
                return True
        except Exception as e:
            _logger.debug("refined 加载失败 %s.%s: %s", region_name, comp_name, e)
        return False





