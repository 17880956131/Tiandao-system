# -*- coding: utf-8 -*-
r"""
WeightRegistry — 统一权重/参数/数据配置表

从 configs/common/weights/weight_registry.yaml 读取所有模型权重、参数文件、数据文件
的路径配置，替代各模块中的硬编码 .pt/.npy/路径字符串。

v2.0 升级:
  - 集成 StorageLayer — 统一权重保存/加载/校验 (safetensors + sha256)
  - 改用 path_canon 统一路径规范
  - 向下兼容原有 resolve_model / resolve_param / resolve_data API

核心功能:
  load              — 加载 YAML 配置
  resolve_model     — 解析模型权重路径 (扫描+优先+下载)
  save_model_weights — 通过 StorageLayer 保存模型权重 (safetensors + hash)
  load_model_weights — 通过 StorageLayer 加载模型权重 (hash 校验)
  list_models       — 列出所有已注册模型
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import os
from typing import Dict, List, Optional, Any

from common.L1_0_definitions.constants.path_constants import config_get, resolve
from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger("WeightRegistry")


class WeightRegistry(ToolBase):

    _instance: Optional["WeightRegistry"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def __init__(self, config_path: str = None):
        if getattr(self, "_init_done", False):
            return
        self._init_done = True

        if config_path is None:
            # P327: 优先走配置路由；路由不可用时降级为 path_registry 解析
            try:
                from common.L3_0_base.config.config_router import get_config_path
                config_path = get_config_path("weight_registry", required=False)
            except Exception:
                config_path = None
            if not config_path:
                config_path = str(resolve('weight_registry_config', 'configs/common/weights/weight_registry.yaml'))
        self._path = config_path
        self._config: Dict[str, Any] = {}
        self._loaded: bool = False
        self._project_root = str(path_canon.project_root)
        self._storage = None

    def _get_storage(self):
        if self._storage is None:
            try:
                from common.L4_0_engines.infra.storage.layer import StorageLayer
                self._storage = StorageLayer()
            except ImportError:
                logger.warning("L4 StorageLayer 不可用，weight_registry 降级为无存储模式")
                self._storage = None
        return self._storage

    # ── 加载 ──────────────────────────────────────────────────

    def load(self) -> Dict[str, Any]:
        try:
            import yaml
            with open(self._path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
        except Exception as e:
            logger.warning("weight_registry.yaml 加载失败: %s", str(e)[:60])
            self._config = {}
            return self._config

        self._loaded = True
        models = self._config.get("models", {})
        data = self._config.get("data", {})

        # components 格式（v2 weight_registry.yaml）与 models 段合并：
        # models 段已有同名键则保持权威配置不覆盖；仅 models 缺失的组件
        # （如 third_party_models 外部权重）按 sources 生成 scan_order 供 resolve_model 消费。
        components = self._config.get("components", {})
        if components:
            from pathlib import Path as _Path
            for comp_name, comp_cfg in components.items():
                if comp_name in models:
                    continue
                sources = comp_cfg.get("sources", [])
                if not sources:
                    continue
                sorted_sources = sorted(sources, key=lambda s: s.get("priority", 99))
                scan_order = [s["path"] for s in sorted_sources if s.get("path")]
                search_paths = list({_Path(p).parent.as_posix() for p in scan_order})
                models[comp_name] = {
                    "scan_order": scan_order,
                    "search_paths": search_paths,
                    "file": scan_order[0] if scan_order else "",
                }
            self._config["models"] = models

        logger.info("WeightRegistry 加载: %d 模型, %d 数据条目",
                      len(models), len(data))
        return self._config

    # ── 模型权重解析 ──────────────────────────────────────────

    def resolve_model(self, model_key: str,
                       preferred: str = None) -> Optional[str]:
        """解析模型权重文件路径

        按 scan_order 搜索配置的 search_paths 目录。
        若未找到且 download_on_missing=True，返回名称供 ultralytics 下载。

        Args:
          model_key: 模型键名 (如 "yolo")
          preferred: 优先使用的模型名 (覆盖 scan_order)

        Returns:
          权重文件的绝对路径，或模型名称字符串
        """
        cfg = self._config.get("models", {}).get(model_key, {})
        if not cfg:
            logger.warning("模型 '%s' 未在 weight_registry.yaml 注册", model_key)
            return preferred

        scan = [preferred] if preferred else []
        scan.extend(cfg.get("scan_order", []))

        search = list(cfg.get("search_paths", []))
        search = [self._expand_path(p) for p in search]

        for model_name in scan:
            path = self._find_file(self._expand_path(model_name), search)
            if path:
                logger.info("resolve_model(%s): %s → %s", model_key, model_name, path)
                return path

        if cfg.get("download_on_missing"):
            name = scan[0] if scan else cfg.get("default", "")
            return str(resolve('data_models_dir', 'data/models')) + '/yolo/weights/' + (name if name.endswith(".pt") else f"{name}.pt")

        return None

    def resolve_model_path(self, model_key: str) -> Optional[str]:
        """获取单文件模型权重绝对路径

        适用于 model 注册表中的单文件条目 (file: "data/weights/xxx.pth")。
        """
        cfg = self._config.get("models", {}).get(model_key, {})
        if not cfg:
            return None
        file_rel = cfg.get("file", "")
        if file_rel:
            return self._expand_path(file_rel)
        if cfg.get("directory"):
            return self._expand_path(cfg["directory"])
        return None

    def resolve_hf_model_id(self, model_key: str) -> Optional[str]:
        """获取 HuggingFace 模型 ID

        适用于 model 注册表中的 HuggingFace 条目 (model_id: "org/model-name")。
        """
        cfg = self._config.get("models", {}).get(model_key, {})
        if not cfg or cfg.get("type") != "huggingface":
            return None
        return cfg.get("model_id")

    def resolve_files(self, model_key: str) -> List[str]:
        """解析模型的所有权重文件路径

        Args:
          model_key: 模型键名 (如 "cognitive_matrix")

        Returns:
          绝对路径列表
        """
        cfg = self._config.get("models", {}).get(model_key, {})
        if not cfg:
            return []

        directory = self._expand_path(cfg.get("directory", ""))
        files = cfg.get("files", [])
        if directory:
            return [os.path.join(directory, f) for f in files]
        return files

    # ── 参数/数据解析 ─────────────────────────────────────────

    def resolve_param(self, param_key: str) -> Optional[str]:
        return self._resolve_section("params", param_key)

    def resolve_checkpoint_path(self, filename: str = "best_model.pt") -> str:
        """获取检查点目录下的文件绝对路径"""
        root = self._config.get("global", {}).get("checkpoints_root", "checkpoints")
        return os.path.join(self._expand_path(root), filename)

    def resolve_data(self, data_key: str) -> Optional[str]:
        return self._resolve_section("data", data_key)

    def _resolve_section(self, section: str, key: str) -> Optional[str]:
        cfg = self._config.get(section, {}).get(key, {})
        if not cfg:
            return None
        path = cfg.get("path", "")
        return self._expand_path(path)

    # ── 搜索 ──────────────────────────────────────────────────

    def search_weights(self, pattern: str,
                        root: str = None) -> List[str]:
        """在权重根目录下搜索文件"""
        if root is None:
            root = self._expand_path(
                self._config.get("global", {}).get("weights_root", "data/weights"))
        search_dir = root if os.path.isabs(root) else os.path.join(
            self._project_root, root)
        if not os.path.isdir(search_dir):
            return []
        results = []
        for r, _, files in os.walk(search_dir):
            for f in files:
                if f == pattern or f.startswith(pattern.replace("*", "")):
                    results.append(os.path.join(r, f))
        return sorted(results)

    # ── 查询 ──────────────────────────────────────────────────

    def list_models(self) -> Dict[str, Any]:
        models = self._config.get("models", {})
        return {
            key: {
                "default": cfg.get("default", ""),
                "type": cfg.get("type", "unknown"),
                "scan_order": cfg.get("scan_order", []),
            }
            for key, cfg in models.items()
        }

    def get_extensions(self, category: str = None) -> List[str]:
        fmts = self._config.get("formats", {})
        if category:
            return fmts.get(category, [])
        result = []
        for exts in fmts.values():
            result.extend(exts)
        return result

    def get_status(self) -> Dict[str, Any]:
        return {
            "loaded": self._loaded,
            "config_path": self._path,
            "models": len(self._config.get("models", {})),
            "params": len(self._config.get("params", {})),
            "data": len(self._config.get("data", {})),
            "formats": list(self._config.get("formats", {}).keys()),
        }

    # ── 世代堆栈 (Generational Stack) ─────────────────────────

    def get_generational_config(self, model_key: str) -> Dict[str, Any]:
        """获取模型的世代叠加配置

        [N12] 懒加载：__init__ 只置空 _config，配置在 load() 里读盘。此前直接读
        self._config 会在未 load 时返回 enabled=False / generations=[]，
        调用方（如 bootstrap_adapter 的世代加载段）会据此误判"该模型没有世代"
        而整段跳过——静默失败。
        """
        if not self._loaded:
            self.load()
        model_cfg = self._config.get("models", {}).get(model_key, {})
        return model_cfg.get("generational_stack", {
            "enabled": False,
            "max_generations": 5,
            "blend_method": "weighted_sum",
            "alpha_decay": 0.8,
            "consistency_loss_weight": 0.1,
            "generations": [],
        })

    def is_generational_enabled(self, model_key: str) -> bool:
        """检查世代叠加是否启用"""
        return self.get_generational_config(model_key).get("enabled", False)

    def list_generations(self, model_key: str) -> List[Dict[str, Any]]:
        """列出模型的所有世代记录"""
        cfg = self.get_generational_config(model_key)
        return cfg.get("generations", [])

    def get_generation_path(self, model_key: str, generation: int) -> Optional[str]:
        """获取指定世代的权重路径。

        [N12] registry 里 `file` 登记的是世代目录内的 manifest.json（如
        `gen_11_full/manifest.json`）。直接把它交给 torch.load 会得到
        `invalid load key, '{'`。因此当登记项是 JSON 时，返回其所在**目录**，
        由 load_model_weights(override_path=...) 做目录合并；非 JSON 原样返回。
        """
        gens = self.list_generations(model_key)
        for g in gens:
            if g.get("generation") == generation:
                filename = g.get("file")
                if filename:
                    path = os.path.join(self._get_generations_dir(model_key), filename)
                    if filename.endswith(('.json', '.yaml', '.yml')):
                        gen_dir = os.path.dirname(path)
                        return gen_dir if os.path.isdir(gen_dir) else path
                    return path
        return None

    def get_latest_generation(self, model_key: str) -> Optional[Dict[str, Any]]:
        """获取最新世代记录"""
        gens = self.list_generations(model_key)
        return gens[-1] if gens else None

    def get_kg_generation_map(self) -> Dict[str, Any]:
        """[kg-align] 双向交叉查询：返回 model_key→generation→kg_version 映射。
        可回答：①给定model_key+generation→kg_version；②给定kg_version→哪些世代。"""
        result = {"by_model": {}, "by_kg_version": {}}
        for mk, mcfg in self._config.get("models", {}).items():
            for gen in mcfg.get("generational_stack", {}).get("generations", []):
                gn = gen.get("generation")
                kv = gen.get("kg_version")
                if gn is None:
                    continue
                result["by_model"].setdefault(mk, {})[gn] = kv
                if kv:
                    result["by_kg_version"].setdefault(kv, []).append(f"{mk}#g{gn}")
        return result

    def sync_weight_snapshot_to_kg(self) -> bool:
        """[kg-align] 把各模型最新世代快照写入独立运行态快照文件。

        运行态 ``weight_generations`` 快照不进 KG 静态台账 VERSIONS.json（规则 X：
        运行态世代数据禁入库）；落盘到 ``data/knowledge/weight_generations.json``
        （gitignore）。VERSIONS.json 只承载静态 KG 版本记录。
        快照结构：{model_key: {generation, kg_version}}。
        """
        try:
            import json as _json
            import time as _time
            from common.L5_0_core.path_canon import path_canon
            snap_path = path_canon.canonicalize(
                "data/knowledge/weight_generations.json")
            os.makedirs(os.path.dirname(snap_path), exist_ok=True)
            # 汇总各模型最新世代（来源为内存世代栈，不读 KG 台账）
            snapshot = {}
            for mk in self._config.get("models", {}).keys():
                latest = self.get_latest_generation(mk)
                if latest:
                    snapshot[mk] = {
                        "generation": latest.get("generation"),
                        "kg_version": latest.get("kg_version"),
                    }
            payload = {
                "weight_generations": snapshot,
                "updated_at": _time.time(),
            }
            with open(snap_path, "w", encoding="utf-8") as f:
                _json.dump(payload, f, indent=2, ensure_ascii=False)
            return True
        except Exception:
            return False

    def push_generation(self, model_key: str, 
                         phase: str,
                         loss: float,
                         filename: str,
                         kg_version: str = None) -> int:
        """记录新一代权重到配置
        
        Args:
            model_key: 模型键名
            phase: 训练阶段
            loss: 损失值
            filename: 权重文件名
            kg_version: 可选，对齐的KG版本（默认自动取 VERSIONS.json current）
        
        Returns:
            新世代编号
        """
        model_cfg = self._config.setdefault("models", {}).setdefault(model_key, {})
        gen_cfg = model_cfg.setdefault("generational_stack", {
            "enabled": True,
            "max_generations": 5,
            "blend_method": "weighted_sum",
            "alpha_decay": 0.8,
            "consistency_loss_weight": 0.1,
            "generations": [],
        })
        
        gens = gen_cfg.setdefault("generations", [])
        # [P908-3 修复 2026-11-11] 世代号取「现存记录最大 generation +1」，
        # 不再用 len(gens)+1。历史 bug：max_generations=5 裁剪后 len(gens) 恒为 5，
        # 新世代号冻结为 6，与真实世代号脱钩——日志打 g6、落盘 generation 字段
        # 初始写成 6，靠调用方事后 patch 回权威编号才落盘正确。此修复使 push_generation
        # 内部自洽：新号与调用方 commit_gen=max(generation)+1 同源，日志与落盘字段
        # 同时正确，调用方 patch-back 退化为幂等写。
        _existing_max = max((int(g.get("generation", 0) or 0) for g in gens), default=0)
        new_gen_num = _existing_max + 1

        # [2026-11-07 时间溯源] 世代登记必须自带绝对时间锚点：此前实测 5 条记录
        # 只有编号/文件/loss，无任何时间字段——无法回答"这个世代何时产生、
        # 由哪个进程产生、跨没跨日/跨没跨年"。四条口径同时写：
        #   ① UTC ISO（机器比对唯一基准） ② 本地 ISO（人对日志/文件 mtime）
        #   ③ epoch 秒（跨时区唯一锚点）   ④ 日历定位（年/世纪/季度/ISO 周）
        # 另记进程身份（pid/主机），区分"同一世代号由不同实例产生"的歧义。
        try:
            import os as _os_t
            import socket as _socket_t
            from datetime import datetime as _dt_t, timezone as _tz_t
            _utc_now = _dt_t.now(_tz_t.utc)
            _local_now = _dt_t.now().astimezone()
            _iso_cal = _local_now.isocalendar()
            _time_meta = {
                "committed_at_utc": _utc_now.isoformat(),
                "committed_at_local": _local_now.isoformat(),
                "committed_at_human": _local_now.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "timezone_name": _local_now.tzname() or "unknown",
                "timezone_offset": _local_now.strftime("%z"),
                "epoch_seconds": round(_utc_now.timestamp(), 6),
                "calendar": {
                    "year": _local_now.year,
                    "century": (_local_now.year - 1) // 100 + 1,
                    "quarter": (_local_now.month - 1) // 3 + 1,
                    "iso_week": _iso_cal[1],
                    "day_of_year": int(_local_now.strftime("%j")),
                },
                "pid": _os_t.getpid(),
                "hostname": _socket_t.gethostname(),
            }
        except Exception:
            _time_meta = {}
        
        # 计算 alpha（越新越大）
        alpha = min(1.0, 0.3 + 0.15 * (new_gen_num - 1))
        
        # [kg-align] 自动取 KG 当前版本（可选参数覆盖）
        if kg_version is None:
            try:
                import json as _json
                from common.L5_0_core.path_canon import path_canon
                _vpath = path_canon.canonicalize("data/knowledge/VERSIONS.json")
                import os as _os
                if _os.path.exists(_vpath):
                    with open(_vpath, "r", encoding="utf-8") as _f:
                        kg_version = _json.load(_f).get("current")
            except Exception:
                kg_version = None

        gens.append({
            "generation": new_gen_num,
            "phase": phase,
            "file": filename,
            "loss": loss,
            "alpha": alpha,
            "kg_version": kg_version,
            # [P680] 基座+delta 链语义：mode=base/delta；认知梯度锚点（方向余弦/delta_norm）
            "mode": getattr(self, "_cur_gen_mode", "delta"),
            "direction_cosine": getattr(self, "_cur_gen_dircos", None),
            "delta_norm": getattr(self, "_cur_gen_dnorm", None),
            # [2026-11-07] 绝对时间锚点（UTC/本地/epoch/日历/进程身份），见上 _time_meta
            **_time_meta,
        })
        
        # 超过最大世代数时移除最老的
        max_gens = gen_cfg.get("max_generations", 5)
        while len(gens) > max_gens:
            removed = gens.pop(0)
            logger.info("移除最老世代记录: %s g%d", model_key, removed.get("generation"))
        
        # [P1-fix 2026-07-30] 写回 YAML 持久化世代索引
        self._persist_config()

        # [kg-align] 自动同步权重快照到 KG VERSIONS（config-gated）
        try:
            auto_sync = self._config.get("kg_alignment", {}).get("auto_sync_to_kg", True)
            if auto_sync:
                self.sync_weight_snapshot_to_kg()
        except Exception as e:
            logger.warning("push_generation 操作失败: %s", e)

        logger.info("记录新世代: %s g%d (phase=%s, loss=%.4f)", 
                     model_key, new_gen_num, phase, loss)
        return new_gen_num

    def _persist_config(self):
        """将当前 _config 写回 YAML 文件（世代索引持久化）"""
        try:
            import yaml
            with open(self._path, "w", encoding="utf-8") as f:
                yaml.dump(self._config, f, allow_unicode=True,
                          default_flow_style=False, sort_keys=False)
        except Exception as e:
            logger.warning("世代索引写回YAML失败: %s", e)

    def resolve_generation_dir(self, model_key: str,
                               generation: Optional[int] = None) -> str:
        """解析世代目录（weights_root + generations/<model_key> 拼接的唯一单点）。

        Args:
            model_key: 模型键名（如 orchestrator_unified）
            generation: 给定世代号 → 返回该代目录 ``gen_{N}_full``；
                        None → 返回该 model_key 的世代根目录。

        Returns:
            绝对路径（形态与历史 ``_get_generations_dir`` 一致）。weights_root 仍由
            ``global.weights_root`` → ``config_get('paths','weights_dir')`` 双兜底
            取得，禁止硬编码根；``generations`` 层级名与 model_key 的拼接只出现在本处。
        """
        weights_root = self._config.get("global", {}).get(
            "weights_root",
            str(config_get('paths', 'weights_dir', default='data/weights')))
        root = os.path.join(self._expand_path(weights_root),
                            "generations", model_key)
        if generation is not None:
            root = os.path.join(root, f"gen_{int(generation)}_full")
        return root

    def _get_generations_dir(self, model_key: str) -> str:
        """获取世代权重存储目录（兼容封装，委托 resolve_generation_dir）"""
        return self.resolve_generation_dir(model_key)

    def load_generational_stack(self, model_key: str, 
                                 max_generations: Optional[int] = None):
        """加载多代权重到 CognitiveWeightStack
        
        Args:
            model_key: 模型键名
            max_generations: 最大加载世代数（None则用配置值）
        
        Returns:
            CognitiveWeightStack 实例
        """
        from .cognitive_stack import CognitiveWeightStack
        
        gen_cfg = self.get_generational_config(model_key)
        if max_generations is None:
            max_generations = gen_cfg.get("max_generations", 5)
        
        stack = CognitiveWeightStack(
            max_generations=max_generations,
            blend_method=gen_cfg.get("blend_method", "weighted_sum"),
            alpha_decay=gen_cfg.get("alpha_decay", 0.8),
        )
        
        # 加载各世代权重
        gens = gen_cfg.get("generations", [])
        for gen_info in gens[-max_generations:]:
            gen_num = gen_info.get("generation", 0)
            filename = gen_info.get("file", "")
            phase = gen_info.get("phase", "unknown")
            loss = gen_info.get("loss", 0.0)
            alpha = gen_info.get("alpha", 1.0)
            
            gen_path = os.path.join(self._get_generations_dir(model_key), filename)
            
            if os.path.exists(gen_path):
                try:
                    # 通过 StorageLayer 加载
                    weights = self.load_model_weights(model_key, override_path=gen_path)
                    if weights:
                        stack.push(
                            weights=weights,
                            phase=phase,
                            loss=loss,
                            alpha=alpha,
                        )
                        logger.info("加载世代权重: g%d from %s", gen_num, filename)
                except Exception as e:
                    logger.warning("加载世代权重失败 g%d: %s", gen_num, e)
            else:
                logger.warning("世代权重文件不存在: g%d (%s)", gen_num, gen_path)
        
        logger.info("世代堆栈加载完成: %d/%d 世代", 
                     stack.size, len(gens))
        return stack

    # ── 辅助 ──────────────────────────────────────────────────

    def _expand_path(self, path: str) -> str:
        if not path or os.path.isabs(path):
            return path
        path = path.replace("${weights_root}",
                              self._config.get("global", {}).get(
                                  "weights_root", str(config_get('paths', 'weights_dir', default='data/weights'))))
        path = path.replace("${params_root}",
                              self._config.get("global", {}).get(
                                  "params_root", "data/params"))
        path = path.replace("${data_root}",
                              self._config.get("global", {}).get(
                                  "data_root", "data"))
        if path == ".":
            return self._project_root
        if path.startswith("data") or path.startswith("weights") or path.startswith("services"):
            return os.path.join(self._project_root, path)
        return path

    def _find_file(self, name: str, search_dirs: List[str]) -> Optional[str]:
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for candidate in (name, name + ".pt", name):
                full = os.path.join(d, candidate)
                if os.path.isfile(full) and self._is_valid(full):
                    return os.path.abspath(full)
        return None

    @staticmethod
    def _is_valid(path: str) -> bool:
        try:
            return os.path.getsize(path) > 1024
        except OSError:
            return False

    # ── v2.0: 与 StorageLayer 集成的统一保存/加载 ──────

    def save_model_weights(self,
                           model_key: str,
                           state_dict: Dict[str, Any],
                           version: str = None,
                           step: int = None,
                           loss: float = None,
                           fmt: str = "safetensors") -> Optional[str]:
        """通过 StorageLayer 保存模型权重

        Args:
            model_key: 模型在 weight_registry.yaml 中的注册键
            state_dict: PyTorch state_dict
            version: 版本号
            step: 训练步数
            loss: 当前 loss
            fmt: 格式 (safetensors/pt)

        Returns:
            保存文件的绝对路径，失败返回 None
        """
        cfg = self._config.get("models", {}).get(model_key, {})
        arch = cfg.get("description", cfg.get("type", "unknown"))
        storage = self._get_storage()
        return storage.save_model_weights(
            name=model_key,
            state_dict=state_dict,
            version=version,
            arch=arch,
            step=step,
            loss=loss,
            fmt=fmt,
        )

    def _load_from_override(self, model_key: str, override_path: str) -> Optional[Dict[str, Any]]:
        """[N12] 按显式路径只读加载一代权重。

        - 目录：合并目录内全部 .pt/.pth/.bin 为一个扁平 dict。世代快照的键本身
          已带组件前缀（如 `vision_encoder/feature_projection.module.weight`），
          因此合并不会撞键，可直接供 CognitiveWeightStack.add() 逐键累加。
        - 文件：torch.load 后返回 state_dict。
        - 不写入 StorageLayer：世代快照不是"导入模型权重"，避免把训练中间态
          冒充成模型正式权重。
        """
        import torch
        try:
            if os.path.isdir(override_path):
                merged: Dict[str, Any] = {}
                files = sorted(
                    f for f in os.listdir(override_path)
                    if f.endswith(('.pt', '.pth', '.bin'))
                )
                loaded = 0
                for fname in files:
                    try:
                        sd = torch.load(os.path.join(override_path, fname),
                                        map_location='cpu', weights_only=False)
                    except Exception as e:
                        logger.warning("[N12] %s/%s 加载失败: %s", model_key, fname, e)
                        continue
                    if isinstance(sd, dict) and isinstance(sd.get('state_dict'), dict):
                        sd = sd['state_dict']
                    if not isinstance(sd, dict):
                        continue
                    for k, v in sd.items():
                        if hasattr(v, 'numel'):
                            merged[k] = v
                    loaded += 1
                logger.info("[N12] 世代目录加载[%s] %s: files=%d/%d keys=%d",
                            model_key, override_path, loaded, len(files), len(merged))
                return merged or None

            if os.path.isfile(override_path):
                sd = torch.load(override_path, map_location='cpu', weights_only=False)
                if isinstance(sd, dict) and isinstance(sd.get('state_dict'), dict):
                    sd = sd['state_dict']
                if isinstance(sd, dict) and any(hasattr(v, 'numel') for v in sd.values()):
                    logger.info("[N12] 世代文件加载[%s] %s: keys=%d",
                                model_key, override_path, len(sd))
                    return sd
                logger.warning("[N12] %s 不是张量字典（疑似 manifest/JSON），按不可用处理",
                               override_path)
                return None

            logger.warning("[N12] override_path 不存在: %s", override_path)
            return None
        except Exception as e:
            logger.warning("[N12] override_path 加载失败 %s: %s", override_path, e)
            return None

    def load_model_weights(self,
                           model_key: str,
                           version: str = None,
                           verify_hash: bool = True,
                           override_path: str = None) -> Optional[Dict[str, Any]]:
        """通过 StorageLayer 加载模型权重

        加载顺序:
          1. override_path 指定时 → 直接按该路径加载（[N12] 见 _load_from_override）
          2. StorageLayer metadata 中有记录 → 直接加载 (带 hash 校验)
          3. 按 weight_registry.yaml 的配置搜索文件 → 找到后用 StorageLayer 注册

        Args:
            model_key: 模型注册键
            version: 版本号 (可选)
            verify_hash: 是否校验 hash
            override_path: [N12] 显式路径（单个权重文件或世代目录）。
                          传此参数时跳过 StorageLayer 搜索与导入，只做只读加载。

        Returns:
            state_dict，失败返回 None
        """
        if override_path:
            return self._load_from_override(model_key, override_path)

        storage = self._get_storage()
        if storage.has_weights(model_key):
            return storage.load_model_weights(model_key, version=version, verify_hash=verify_hash)

        resolved_path = self.resolve_model(model_key)
        if resolved_path and os.path.isfile(resolved_path):
            import torch
            try:
                state_dict = torch.load(resolved_path, map_location='cpu', weights_only=False)
                if isinstance(state_dict, dict) and all(hasattr(v, 'shape') for v in state_dict.values()):
                    cfg = self._config.get("models", {}).get(model_key, {})
                    arch = cfg.get("description", cfg.get("type", "unknown"))
                    storage.save_model_weights(
                        name=model_key,
                        state_dict=state_dict,
                        version=version or "imported",
                        arch=arch,
                        fmt="safetensors",
                    )
                    logger.info("已将 %s 导入 StorageLayer: %s", model_key, resolved_path)
                return state_dict
            except Exception as e:
                logger.warning("加载 %s 权重失败: %s", model_key, e)

        return None

    def has_weights(self, model_key: str) -> bool:
        """检查模型是否已有权重"""
        storage = self._get_storage()
        if storage.has_weights(model_key):
            return True
        path = self.resolve_model(model_key)
        return bool(path and os.path.isfile(path))

    def get_weight_meta(self, model_key: str) -> Optional[Dict[str, Any]]:
        """获取权重元数据"""
        storage = self._get_storage()
        meta = storage.get_weight_meta(model_key)
        if meta is not None:
            return {
                "name": meta.name,
                "version": meta.version,
                "path": meta.path,
                "format": meta.format,
                "hash": meta.hash,
                "arch": meta.arch,
                "step": meta.step,
                "loss": meta.loss,
                "timestamp": meta.timestamp,
            }
        return None

    def save_checkpoint(self,
                        model_key: str,
                        state_dict: Dict[str, Any],
                        optimizer_state: Optional[Dict] = None,
                        scheduler_state: Optional[Dict] = None,
                        step: int = 0,
                        loss: Optional[float] = None,
                        extra: Optional[Dict] = None) -> Optional[str]:
        """保存完整训练检查点"""
        storage = self._get_storage()
        return storage.save_checkpoint(
            name=model_key,
            state_dict=state_dict,
            optimizer_state=optimizer_state,
            scheduler_state=scheduler_state,
            step=step,
            loss=loss,
            extra=extra,
        )

    def load_checkpoint(self,
                        model_key: str,
                        step: Optional[int] = None) -> Optional[Dict]:
        """加载训练检查点"""
        storage = self._get_storage()
        return storage.load_checkpoint(model_key, step=step)


__all__ = ["WeightRegistry"]

