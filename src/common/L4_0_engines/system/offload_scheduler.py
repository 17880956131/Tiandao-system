# -*- coding: utf-8 -*-
"""[P777] 核显磁盘 Offload 调度器 — 冷组件权重 int8 落盘换出 / 按需换入

背景（UMA 统一内存）：
  Arc 130T 核显无独立显存二级空间，torch XPU tensor 与系统内存同池。
  唯一真二级存储 = NVMe 磁盘。本调度器把低频冷组件权重换出到磁盘（int8 分片），
  释放常驻内存；需要时按 LRU/事件触发换入（反量化 float32 → copy_ 回参数）。

复用锚点（见 tmp/memory_probe/offload_reuse_anchors.md）：
  - 落盘/反量化：WeightSharder（shard.py:106/119/277；int8 写 :231-237；反量化 :306-310）
  - 闭环先例：P690 mixin（detach().cpu().numpy()→shard / load_module→copy_）
  - 懒态回退：registry.unload() 打回 P594 懒态 → _lazy_get 下次消费自动重建
  - 水位钩子：system_orchestrator.run_forever P484-3 块（每 50 tick，avail<阈值）
  - 训练 pinned：WeightHotSwitcher.is_training_mode() 只读全局查询（零改训练热路径）

判热策略（LRU + 频率双判据，不碰训练/管线热路径）：
  - 访问记录只覆盖本调度器自己 swap_in() 过的组件（需求路径自然记录）；
  - 常驻组件首次换出候选排序 = 从未被本调度器见过（最冷）优先 → 同档按 registry
    装配顺序（list_all dict 序）最旧先换；
  - 已记录访问的组件按 last_access_tick 升序（LRU）；hot_threshold_calls 以上常驻。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from common.L5_0_core.path_canon import path_canon

logger = logging.getLogger("OffloadScheduler")


def _detect_offload_tier() -> "tuple[str, Dict[str, Any]]":
    """[P792] 轻量硬件拓扑探测 → 四档之一（启动一次，勿在热路径调用）。

    判定优先级：low_memory（总内存<16GB）> dGPU（独立 VRAM≥4GB 可用 CUDA）
    > hdd（落盘测速 <150MB/s）> 默认 uma_nvme。
    返回 (tier_name, facts_dict)。测速用 8MB tmp 小文件，后即删（不磨损盘）。"""
    facts: Dict[str, Any] = {}
    # ── 系统内存档 ──
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        facts["ram_gb"] = round(ram_gb, 1)
    except Exception as e:  # noqa: BLE001
        logger.debug("_detect_offload_tier 执行失败: %s", e)
        ram_gb = 32.0

    # ── 显存拓扑档（兼容 XPU 被 P610 禁用=UMA 情形）──
    vram_gb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception as e:  # noqa: BLE001
        logger.debug("_detect_offload_tier 执行失败: %s", e)
        vram_gb = 0.0
    facts["vram_gb"] = round(vram_gb, 1)
    facts["dGPU"] = vram_gb >= 4.0

    # ── 存储测速档（8MB tmp 小文件读写计时）──
    io_mb_s = 999.0
    try:
        import os, tempfile
        tmpf = Path(tempfile.gettempdir()) / "p792_iobench.bin"
        blob = os.urandom(8 * 1024 * 1024)
        t0 = time.perf_counter()
        tmpf.write_bytes(blob)
        tmpf.read_bytes()
        dt = time.perf_counter() - t0
        io_mb_s = (8 * 2) / max(dt, 1e-3)  # 读+写合计 16MB
        tmpf.unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001
        logger.debug("_detect_offload_tier 执行失败: %s", e)
        io_mb_s = 999.0
    facts["io_mb_s"] = round(io_mb_s, 0)
    facts["is_hdd"] = io_mb_s < 150.0

    # ── 档选择（优先级序）──
    if ram_gb < 16.0:
        tier = "low_memory"
    elif vram_gb >= 4.0:
        tier = "dgpu"
    elif io_mb_s < 150.0:
        tier = "hdd"
    else:
        tier = "uma_nvme"
    return tier, facts


class OffloadScheduler:
    """磁盘 Offload 调度器（系统服务，由 SystemOrchestrator 持有）。

    生命周期：run_forever 水位块每 tick_every_ticks 调 tick(avail_mb)；
    换出动作每 tick 最多 max_swap_out_per_tick 个组件（防阻塞认知环）。
    """

    def __init__(self, registry: Any = None,
                 regions_getter: Optional[Callable[[], Any]] = None):
        # ── 配置加载（P363：config_router 自动扫描 configs/systems/ 即注册）──
        self._cfg: Dict[str, Any] = {}
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            self._cfg = (load_yaml_config("offload_scheduler") or {}).get(
                "offload_scheduler") or {}
        except Exception as e:  # noqa: BLE001 — 配置缺失降级为禁用
            logger.debug("__init__ 执行失败: %s", e)
            self._cfg = {}

        # ── [P792] 硬件自适应档检测（启动一次；显式 yaml 字段 > 档默认）──
        self._tier: str = "uma_nvme"
        _tier_defaults: Dict[str, Any] = {}
        try:
            _tiers = self._cfg.get("hardware_tiers") or {}
            if _tiers:
                self._tier, _facts = _detect_offload_tier()
                _tier_defaults = dict(_tiers.get("tier_default") or {})
                _tier_defaults.update(_tiers.get(self._tier) or {})
                logger.info("[P792] 硬件档=%s facts=%s", self._tier, _facts)
        except Exception as e:  # noqa: BLE001 — 探测失败走档默认外回退
            logger.warning("[P792] 硬件档探测失败(走基线): %r", e)

        self.enabled = bool(self._cfg.get("enabled", False))
        self.watermark_gb = float(self._cfg.get(
            "watermark_gb", _tier_defaults.get("watermark_gb", 2.5)))
        self.max_chunk_mb = int(self._cfg.get(
            "max_chunk_mb", _tier_defaults.get("max_chunk_mb", 256)))
        self.quantize = bool(self._cfg.get(
            "quantize", _tier_defaults.get("quantize", True)))
        self.max_swap_out_per_tick = int(self._cfg.get(
            "max_swap_out_per_tick",
            _tier_defaults.get("max_swap_out_per_tick", 1)))
        self.hot_threshold_calls = int(self._cfg.get(
            "hot_threshold_calls",
            _tier_defaults.get("hot_threshold_calls", 10)))
        self._prefetch_depth = int(self._cfg.get("prefetch_depth", 1))
        self._pinned = set(self._cfg.get("pinned_components") or [])
        # [P857] 训练 run 结束事件驱动换出（不等水位）
        self._trigger_on_run_end = bool(
            self._cfg.get("trigger_on_run_end", True))
        # [P1038-28] 冷层跨重启恢复开关：启动期扫描磁盘重建换出态
        self._recover_enabled = bool(
            self._cfg.get("recover_on_startup", True))

        # ── 训练组件名单并入永久 pinned（P777 训练模式分级）──
        # 理由：训练组件高活（每步更新参数/梯度），任何时刻换出都丢训练状态；
        #   非训练组件训练期同样闲置 → 照常 LRU/频率判热可换出。
        # 名单来源：trainable_components_config 指定配置（P363 配置驱动；
        #   默认 "trainable_components"=configs/services/training/trainable/trainable_components.yaml）。
        # 读失败 → 名单为空 → tick 回退训练模式全局 skip（安全保守）。
        self._trainable_cfg_name = str(
            self._cfg.get("trainable_components_config", "trainable_components"))
        self._trainable_names: set = set()
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _tc = load_yaml_config(self._trainable_cfg_name) or {}
            if isinstance(_tc, dict):
                _list = _tc.get("trainable_components") or _tc.get("components") or []
            else:
                _list = _tc if isinstance(_tc, list) else []
            for _item in _list:
                if isinstance(_item, dict) and _item.get("id"):
                    self._trainable_names.add(str(_item["id"]))
            self._pinned |= self._trainable_names
            logger.info(
                "[P777] 训练组件名单并入 pinned: %d 个（%s）",
                len(self._trainable_names), self._trainable_cfg_name)
        except Exception as e:  # noqa: BLE001 — 名单缺失降级（tick 全局 skip 兜底）
            logger.warning(
                "[P777] 训练组件名单加载失败(%s)，训练模式将回退全局 skip: %r",
                self._trainable_cfg_name, e)

        # ── 落盘目录（path_canon 规范化；独立 module_name 规避 P720-D1 衰减保护）──
        self._dir = Path(path_canon.canonicalize(
            self._cfg.get("swap_out_dir", "data/offload")))
        self._dir.mkdir(parents=True, exist_ok=True)

        # ── WeightSharder（复用 P748 分片格式）──
        self._sharder = None
        try:
            from common.L4_0_engines.infra.refine.shard import WeightSharder
            self._sharder = WeightSharder(
                shard_dir=str(self._dir),
                max_chunk_mb=self.max_chunk_mb,
                quantize=self.quantize,
            )
        except Exception as e:  # noqa: BLE001 — sharder 不可用则调度器整体降级
            logger.warning("[P777] WeightSharder 初始化失败(调度器降级禁用): %r", e)
            self.enabled = False

        self._registry = registry
        self._regions_getter = regions_getter

        # ── 运行态 ──
        self._offloaded: Dict[str, Dict[str, Any]] = {}   # name → 侧车元数据
        self._access: Dict[str, list] = {}                 # name → [last_tick, call_count]
        self._prefetch = []                                # 预取队列（第一档预留位）
        self.swap_out_events: list = []                    # 事件记录（id/字节/耗时/水位）
        self.swap_in_events: list = []
        # [P857] 训练状态转换追踪（True→False 时触发 drain_cold）
        self._prev_training_active = False
        # [P1038-28] 冷层对账：孤儿/损坏条目登记（只读磁盘，不删任何文件）
        self._orphans: Dict[str, Dict[str, Any]] = {}
        self._recovered: list = []
        if self._recover_enabled:
            self._recover_from_disk()

    # ── 训练 pinned 只读判定（不碰训练热路径）──
    @staticmethod
    def _training_active() -> bool:
        try:
            from common.L4_0_engines.cognitive.weight_hot_switch import (
                WeightHotSwitcher,
            )
            return bool(WeightHotSwitcher.is_training_mode())
        except Exception as e:
            logger.warning("_training_active 执行失败: %s", e)
            return False

    # ── 主入口：水位联动 ──
    def tick(self, avail_mb: float, tick: int = 0) -> Dict[str, Any]:
        """每 N tick 由 run_forever 水位块调用；avail_mb=系统可用内存(MB)。

        语义：avail < watermark_gb*1024 时主动换出冷组件（empty_cache 之前）。
        训练模式全局 pinned，直接返回。"""
        result = {"ticked": False, "swapped_out": [], "avail_mb": avail_mb}
        if not self.enabled or self._registry is None:
            return result
        # 训练模式分级（P777 第二档）：
        #   - 训练组件已并入永久 pinned（__init__），训练期不会进入换出候选；
        #   - 非训练组件训练期照常 LRU/频率判热可换出（释放闲置常驻）；
        #   - 训练组件名单加载失败（_trainable_names 空）→ 回退全局 skip 保守兜底。
        if self._training_active() and not self._trainable_names:
            result["skipped"] = "training_mode_no_trainable_list"
            return result
        if self._training_active():
            result["training_mode"] = True
        # [P857] 训练 run 结束检测：True→False 转换时主动换出冷组件（不等水位）
        _now_training = self._training_active()
        if self._prev_training_active and not _now_training:
            _drain = self.drain_cold(tick)
            if _drain.get("drained"):
                result["p857_drain"] = _drain["drained"]
        self._prev_training_active = _now_training
        if avail_mb >= self.watermark_gb * 1024.0:
            return result
        result["ticked"] = True
        n = 0
        while n < self.max_swap_out_per_tick:
            cand = self._pick_candidate(tick)
            if cand is None:
                break
            freed = self.swap_out(cand, tick, avail_mb)
            if freed is None:
                break
            result["swapped_out"].append({"component": cand, "freed_bytes": freed})
            n += 1
        return result

    # ── region-only 实例解析（region.components 优先，registry 缓存次之）──
    def _resolve_instance(self, name: str) -> Any:
        """候选实例引用解析（P777 四档口径修复）：
        真实驻留容器 = RegionActivation.components（P594 懒实例化缓存处）；
        registry.info._instance 仅部分组件有写回。region 优先，缺失再查 registry。"""
        try:
            regions = self._regions_getter() if self._regions_getter else None
        except Exception as e:
            logger.warning("_resolve_instance 执行失败: %s", e)
            regions = None
        if regions:
            for act in regions.values():
                comps = getattr(act, "components", None)
                if comps and name in comps:
                    return comps[name]
        try:
            return self._registry.peek_instance(name)
        except Exception as e:
            logger.warning("_resolve_instance 执行失败: %s", e)
            return None

    def _collect_candidate_names(self) -> set:
        """候选键集 = region.components 键集 ∪ registry.list_instantiated() 键集。"""
        names: set = set()
        try:
            names |= set(self._registry.list_instantiated().keys())
        except Exception as e:
            logger.warning("_collect_candidate_names 执行失败: %s", e)
        try:
            regions = self._regions_getter() if self._regions_getter else None
            if regions:
                for act in regions.values():
                    comps = getattr(act, "components", None)
                    if comps:
                        names |= set(comps.keys())
        except Exception as e:
            logger.warning("_collect_candidate_names 执行失败: %s", e)
        return names

    # ── 判热选候选（LRU + 频率双判据）──
    def _pick_candidate(self, tick: int) -> Optional[str]:
        try:
            names = self._collect_candidate_names()
        except Exception as e:
            logger.warning("_pick_candidate 执行失败: %s", e)
            return None
        if not names:
            return None
        coldest = None
        coldest_key = None
        for name in names:
            if name in self._offloaded:
                continue                      # 已换出幂等跳过
            if name in self._pinned:
                continue                      # 配置 pinned 白名单（含训练组件名单）
            inst = self._resolve_instance(name)
            if inst is None:
                continue                      # 无可换实例
            if not hasattr(inst, "named_parameters"):
                continue                      # 非 nn.Module，无法安全抽取
            rec = self._access.get(name)
            if rec is not None and rec[1] >= self.hot_threshold_calls:
                continue                      # 频率判热：高频常驻
            # 排序键：未被见过优先（最冷）→ last_access_tick 升序 → 名称
            key = (0, 0, name) if rec is None else (1, rec[0], name)
            if coldest_key is None or key < coldest_key:
                coldest_key = key
                coldest = name
        return coldest

    # ── 换出：detach → int8 落盘 → registry.unload → 清 region 引用 ──
    def swap_out(self, name: str, tick: int = 0,
                 avail_mb: float = 0.0) -> Optional[int]:
        t0 = time.time()
        try:
            info = self._registry.get(name)
            inst = self._resolve_instance(name)
            if inst is None:
                return None
            # P777 四档：region-only 实例（info._instance=None 但 region.components 有）
            # 先补写回 info._instance，否则 registry.unload 因 inst is None 返回 None
            # 导致换出静默失败（三档观察实证：候选池口径缺陷根因）。
            if info is not None and getattr(info, "_instance", None) is None:
                info._instance = inst
            # 1) 参数抽取（P690 同款：detach().cpu().numpy()）
            weights: Dict[str, Any] = {}
            for pname, p in inst.named_parameters():
                try:
                    weights["%s.%s" % (name, pname)] = p.detach().cpu().numpy()
                except Exception as e:
                    logger.warning("swap_out 执行失败: %s", e)
                    continue
            if not weights:
                return None
            # 2) 已有分片不重复落盘
            manifest = self._dir / name / "manifest.json"
            if manifest.exists():
                logger.info("[P777] 复用既有分片不重落盘: %s", name)
            else:
                self._sharder.shard(name, weights)
            total_bytes = int(sum(a.nbytes for a in weights.values()))
            # 3) registry 打回 P594 懒态
            freed = self._registry.unload(name) or total_bytes
            # 4) 同步清理 region.components[name]（三处一致锚点结论）
            self._drop_from_regions(name)
            # 5) 写侧车元数据
            meta = {
                "component_id": name,
                "brain_region": getattr(info, "brain_region", ""),
                "layer_range": "all",
                "total_param_bytes": total_bytes,
                "quant": "q1:int8" if self.quantize else "raw",
                "shard_count": len(self._sharder.get_index(name).chunks)
                if self._sharder.get_index(name) else 0,
                "swapped_out_tick": tick,
                "last_access_tick": self._access.get(name, [tick, 0])[0],
                "swap_in_count": 0,
                "status": "offloaded",
                "source": "memory",
            }
            (self._dir / ("%s.meta.json" % name)).write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            self._offloaded[name] = meta
            dt = (time.time() - t0) * 1000
            self.swap_out_events.append(
                {"component": name, "bytes": total_bytes, "ms": round(dt, 1),
                 "avail_mb": avail_mb, "tick": tick})
            logger.warning(
                "[P777] 换出 %s: %d bytes, %.0fms, 水位=%.0fMB → 磁盘 %s",
                name, total_bytes, dt, avail_mb, self._dir / name)
            return freed
        except Exception as e:  # noqa: BLE001 — 换出失败不阻塞认知环
            logger.warning("[P777] 换出 %s 失败(降级保留驻留): %r", name, e)
            return None

    # ── 换入：registry 重建 → load_module 反量化 → copy_ 回参数 ──
    def swap_in(self, name: str, tick: int = 0) -> bool:
        t0 = time.time()
        try:
            if name not in self._offloaded:
                return False
            inst = self._registry.create_instance(name)
            if inst is None or not hasattr(inst, "named_parameters"):
                logger.warning("[P777] 换入 %s 重建失败(活依赖?)", name)
                return False
            weights = self._sharder.load_module(name)
            if not weights:
                return False
            import torch
            i2n = {id(p): n for n, p in inst.named_parameters()}
            hit = 0
            with torch.no_grad():
                for pname, p in inst.named_parameters():
                    key = "%s.%s" % (name, pname)
                    arr = weights.get(key)
                    if arr is None or tuple(arr.shape) != tuple(p.shape):
                        continue
                    p.copy_(torch.as_tensor(arr, dtype=p.dtype, device=p.device))
                    hit += 1
            # 同步回填 region.components（等价 _lazy_get 回填语义）
            self._seed_into_regions(name, inst)
            # 同时暖住 registry 缓存：create_instance 本身不写回 info._instance
            # （P594 运行态缓存只在 region.components）；不写回则后续 tick 永远看不到
            # 该组件"已实例化"，无法再次判热/换出。
            info = self._registry.get(name)
            if info is not None:
                info._instance = inst
                info._preload_ok = True
                info._preload_error = ""
            meta = self._offloaded.pop(name)
            meta["status"] = "resident"
            meta["swap_in_count"] = int(meta.get("swap_in_count", 0)) + 1
            meta["last_access_tick"] = tick
            self._access[name] = [tick, int(self._access.get(name, [tick, 0])[1]) + 1]
            # [P990] 依赖图预取：确定性信号=被引用组件声明的 requires 链；
            # 仅预取当前处于 offload 态的依赖（不做玄学预测，不主动换入活依赖）。
            self._prefetch_requires(name, tick, visited={name})
            dt = (time.time() - t0) * 1000
            self.swap_in_events.append(
                {"component": name, "params_hit": hit, "ms": round(dt, 1),
                 "tick": tick})
            logger.warning("[P777] 换入 %s: params_hit=%d, %.0fms", name, hit, dt)
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("[P777] 换入 %s 失败: %r", name, e)
            return False

    # ── [P990] 依赖图预取：换入组件时连带换入其 requires 链中已换出的依赖 ──
    def _read_requires(self, name: str) -> list:
        """从组件元数据确定性读取 requires 列表（多防御路径，读不到=空）。"""
        try:
            info = self._registry.get(name)
        except Exception as e:
            logger.warning("_read_requires 执行失败: %s", e)
            return []
        if info is None:
            return []
        for getter in (
            lambda: getattr(info, "requires", None),
            lambda: (getattr(info, "_metadata", None) or {}).get("requires"),
            lambda: (getattr(info, "meta", None) or {}).get("requires"),
        ):
            try:
                req = getter()
            except Exception as e:  # noqa: BLE001
                logger.warning("_read_requires 执行失败: %s", e)
                req = None
            if req:
                try:
                    return [str(r) for r in req]
                except Exception as e:  # noqa: BLE001
                    logger.warning("_read_requires 执行失败: %s", e)
                    return []
        return []

    def _prefetch_requires(self, name: str, tick: int, visited: set) -> None:
        """换入 name 后，确定性预取其 requires 链里当前 offload 态的依赖。

        判据（确定性，不做玄学预测）：仅当依赖此刻在 self._offloaded 才连带换入；
        已驻留/不可实例化依赖不动。visited 防环；深度受 prefetch_depth 约束。
        """
        if self._prefetch_depth <= 0:
            return
        for dep in self._read_requires(name):
            if dep in visited:
                continue
            visited.add(dep)
            if dep not in self._offloaded:
                continue  # 未换出（已驻留或不存在）→ 不主动换入
            ok = self.swap_in(dep, tick)
            logger.info("[P990] 依赖预取: %s <- requires %s (%s)",
                        name, dep, "ok" if ok else "skip")

    # ── region.components 同步清理/回填（三处一致）──
    def _drop_from_regions(self, name: str) -> None:
        try:
            regions = self._regions_getter() if self._regions_getter else None
            if not regions:
                return
            for act in regions.values():
                comps = getattr(act, "components", None)
                if comps and name in comps:
                    del comps[name]
        except Exception as e:
            logger.warning("_drop_from_regions 执行失败: %s", e)

    def _seed_into_regions(self, name: str, inst: Any) -> None:
        try:
            regions = self._regions_getter() if self._regions_getter else None
            if not regions:
                return
            info = self._registry.get(name)
            target = getattr(info, "brain_region", "") or ""
            act = regions.get(target)
            if act is not None:
                getattr(act, "components", {})[name] = inst
        except Exception as e:
            logger.warning("_seed_into_regions 执行失败: %s", e)

    # ── [P1038-28] 冷层跨重启恢复：启动期磁盘扫描 / 对账 ──
    def _log_orphan(self, name: str, kind: str, reason: str) -> None:
        """[P1038-S31] 损坏/缺失条目隔离登记后补一条分类 warning。

        仅记录组件标识与原因分类；不打印内部目录路径、不展开异常绝对路径；
        单条目隔离不阻断启动。正常有效条目不触发。
        """
        safe_reason = str(reason or "").replace("\\", "/")[:120]
        logger.warning(
            "[P1038-28] 冷层对账隔离条目: component=%s kind=%s reason=%s",
            name, kind, safe_reason,
        )

    def _read_meta_sidecar(self, meta_path: Path) -> Optional[Dict[str, Any]]:
        """回读侧车 meta.json；解析失败登记 corrupt_meta，返回 None。"""
        name = meta_path.stem.replace(".meta", "")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta root is not an object")
            return meta
        except Exception as e:  # noqa: BLE001 — 单条目失败不阻断启动
            self._orphans[name] = {
                "kind": "corrupt_meta",
                "reason": repr(e),
                "path": str(meta_path),
            }
            self._log_orphan(name, "corrupt_meta", repr(e))
            return None

    def _validate_shard(self, name: str) -> tuple:
        """校验分片目录：manifest 可读、chunk 齐全、hash 校验通过。"""
        mod_dir = self._dir / name
        manifest = mod_dir / "manifest.json"
        if not manifest.exists():
            return False, "manifest.json missing"
        try:
            index = self._sharder.get_index(name)
        except Exception as e:  # noqa: BLE001
            return False, "manifest unreadable: %r" % e
        if index is None or not index.chunks:
            return False, "manifest has no chunks"
        for chunk in index.chunks:
            if not (mod_dir / chunk.file_name).exists():
                return False, "chunk missing: %s" % chunk.file_name
        try:
            ok, msg = self._sharder.verify(name)
            if not ok:
                return False, "verify failed: %s" % msg
        except Exception as e:  # noqa: BLE001
            return False, "verify raised: %r" % e
        return True, ""

    def _recover_from_disk(self) -> None:
        """启动期扫描 swap_out_dir，重建 _offloaded 换出态登记。

        - 有效条目加 source="disk"，与进程内换出（source="memory"）区分；
        - 孤儿/损坏条目登记 self._orphans，只读磁盘、禁止删除文件（规则 X）；
        - 每条目异常隔离，单条失败不阻断启动；目录缺失/不可读则空降级。
        """
        if self._sharder is None or not self._dir.exists():
            return
        try:
            meta_files = sorted(self._dir.glob("*.meta.json"))
        except Exception as e:  # noqa: BLE001
            logger.warning("[P1038-28] 冷层恢复扫描目录失败: %r", e)
            return
        seen: set = set()
        for meta_path in meta_files:
            try:
                stem = meta_path.stem.replace(".meta", "")
                seen.add(stem)
                meta = self._read_meta_sidecar(meta_path)
                if meta is None:
                    continue
                name = str(meta.get("component_id") or stem)
                valid, reason = self._validate_shard(name)
                if not valid:
                    self._orphans[name] = {
                        "kind": "orphan_meta",
                        "reason": reason,
                        "path": str(meta_path),
                    }
                    self._log_orphan(name, "orphan_meta", reason)
                    continue
                meta["source"] = "disk"
                self._offloaded[name] = meta
                self._recovered.append(name)
            except Exception as e:  # noqa: BLE001 — 单条目隔离
                self._orphans[stem] = {
                    "kind": "corrupt_meta",
                    "reason": repr(e),
                    "path": str(meta_path),
                }
                self._log_orphan(stem, "corrupt_meta", repr(e))
        # 有分片目录但缺侧车 meta → 孤儿分片目录（点开头目录/索引跳过）
        try:
            for sub in sorted(self._dir.iterdir()):
                if not sub.is_dir() or sub.name.startswith("."):
                    continue
                if not (sub / "manifest.json").exists():
                    continue
                if sub.name not in seen:
                    self._orphans[sub.name] = {
                        "kind": "orphan_shard_dir",
                        "reason": "manifest exists but sidecar meta missing",
                        "path": str(sub),
                    }
                    self._log_orphan(
                        sub.name, "orphan_shard_dir",
                        "manifest exists but sidecar meta missing")
        except Exception as e:  # noqa: BLE001
            logger.warning("[P1038-28] 孤儿分片目录扫描失败: %r", e)

    def reconciliation_report(self) -> Dict[str, Any]:
        """冷层对账报告（可查询）：已恢复 / 当前换出 / 孤儿损坏登记。"""
        return {
            "dir": str(self._dir),
            "recover_enabled": self._recover_enabled,
            "recovered": list(self._recovered),
            "offloaded": sorted(self._offloaded.keys()),
            "orphans": self._orphans,
        }

    # ── 供未来调用方（事件驱动）查询 ──
    def offloaded_components(self) -> list:
        return sorted(self._offloaded.keys())

    # ── [P857] 训练 run 结束事件：主动换出冷组件（不等水位）──
    def drain_cold(self, tick: int = 0) -> Dict[str, Any]:
        """[P857] 训练 run 结束后立即换出冷组件，不等水位 8GB。

        背景：训练期间 78 个训练组件永久 pinned，水位触发只换出非训练组件
        （每 50 tick 1 个）。训练 run 结束后（is_training_mode=False），
        非训练组件本应可换出但要等 avail<8GB 才触发——此时内存已挤爆。
        本方法在 run 结束事件触发，立即跑换出循环（仍尊重 pinned 名单）。

        配置开关：trigger_on_run_end=false → 空操作零回归。
        安全：仅换出非 pinned / 非训练组件；失败 L8 降级不阻塞。
        """
        result: Dict[str, Any] = {"drained": [], "skipped": False}
        if not self.enabled or not self._trigger_on_run_end:
            result["skipped"] = "disabled_or_config_off"
            return result
        if self._registry is None:
            result["skipped"] = "no_registry"
            return result
        n = 0
        max_drain = max(self.max_swap_out_per_tick * 4, 4)
        while n < max_drain:
            cand = self._pick_candidate(tick)
            if cand is None:
                break
            freed = self.swap_out(cand, tick, avail_mb=0.0)
            if freed is None:
                break
            result["drained"].append({"component": cand, "freed_bytes": freed})
            n += 1
        if result["drained"]:
            logger.warning(
                "[P857] run 结束主动换出 %d 个冷组件: %s",
                n, [d["component"] for d in result["drained"]])
        return result
