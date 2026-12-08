# -*- coding: utf-8 -*-
"""
权重提炼器 — 统一全脑模型所有权重文件的扫描、提炼、合并和加载。

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity
  - 规范名称: WeightRefinery
  - 中文描述: 权重提炼器

解决问题：
  当前 46,542 个权重文件分布在 23 个目录中，使用 6 种格式，
  各管各的命名空间，互不对应。加载入口只硬编码 3 个路径（覆盖率 <2%）。

架构：
  Scanner → Refinery → UnifiedLoader
  扫描所有权重 → 提炼+去重+合并 → 输出到 weights/refined/
  DynamicBrainAssembler 从 refined/ 统一加载

用法：
  python -m common.L4_1_models.matrix.weight_refinery scan    # 扫描所有权重
  python -m common.L4_1_models.matrix.weight_refinery refine  # 提炼+去重+合并
  python -m common.L4_1_models.matrix.weight_refinery report  # 查看报告
"""
from __future__ import annotations

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import os
import json
import logging
import hashlib
import time
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np

_logger = logging.getLogger("WeightRefinery")


# ============================================================================
# 数据模型
# ============================================================================

@dataclass
class WeightSource:
    """单个权重来源"""
    path: str
    format: str                       # pt / safetensors / npz / npy / nshard / gguf
    size_mb: float
    component: str = ""               # 归属组件名
    status: str = "unknown"           # active / archive / duplicate / corrupted / external
    keys_count: int = 0
    key_prefixes: List[str] = field(default_factory=list)
    step: Optional[int] = None
    loss: Optional[float] = None
    duplicate_of: str = ""
    error: str = ""


from common.L4_0_engines.memory._types import RefineryReport


# ============================================================================
# WeightRefinery
# ============================================================================

class WeightRefinery:
    """权重提炼器 — 统一扫描、提炼、加载所有权重"""

    # 所有权重扫描根目录
    SCAN_ROOTS = [
        path_canon.canonicalize("data/checkpoints"),
        path_canon.canonicalize("data/weights"),
        path_canon.canonicalize("data/self_evolving"),
        path_canon.canonicalize("data/seeds"),
        path_canon.canonicalize("data/models"),
    ]

    # 跳过目录（外部模型、缓存等）
    SKIP_DIRS = {
        path_canon.canonicalize("data/models/yolo"),      # YOLO外部模型，非Tiandao产出
        path_canon.canonicalize("data/weights/refined"),  # 提炼输出目录，不重复扫描
        "__pycache__",
    }

    # 支持的文件格式及其加载方式
    FORMAT_LOADERS = {
        ".pt": "_load_pt",
        ".safetensors": "_load_safetensors",
        ".npz": "_load_npz",
        ".npy": "_load_npy",
    }

    # 组件优先级（数字越小越优先）
    DEFAULT_PRIORITY = {
        path_canon.canonicalize("data/weights/separated/"): 1,
        path_canon.canonicalize("data/checkpoints/"): 2,
        path_canon.canonicalize("data/weights/core/"): 2,
        path_canon.canonicalize("data/self_evolving/"): 3,
        path_canon.canonicalize("data/weights/migrated/"): 4,
        path_canon.canonicalize("data/weights/archive/"): 5,
        path_canon.canonicalize("data/weights/current/"): 5,
    }

    def __init__(self):
        self._sources: List[WeightSource] = []
        self._report = RefineryReport()
        # [2026-08-06 P43 执行修复] RefineryReport 集合字段默认 None
        # （memory/_types.py），refine 用 append 累加 → 统一初始化为空列表
        for _f in ("errors", "refined_components", "skipped_components"):
            if getattr(self._report, _f, None) is None:
                setattr(self._report, _f, [])

    # ------------------------------------------------------------------
    # Phase 1: 扫描
    # ------------------------------------------------------------------

    def scan(self) -> List[WeightSource]:
        """扫描所有权重目录，提取元信息。

        Returns:
            所有权重来源列表
        """
        t0 = time.time()
        self._sources = []

        for root in self.SCAN_ROOTS:
            if not os.path.exists(root):
                _logger.debug("扫描根目录不存在: %s", root)
                continue

            for dirpath, dirnames, filenames in os.walk(root):
                # 跳过排除目录
                rel_dir = dirpath.replace("\\", "/")
                if any(rel_dir.startswith(s) for s in self.SKIP_DIRS):
                    continue

                for fname in filenames:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in self.FORMAT_LOADERS:
                        continue

                    fpath = os.path.join(dirpath, fname)
                    try:
                        sz = os.path.getsize(fpath)
                    except OSError as e:
                        _logger.warning("scan 执行失败: %s", e)
                        continue

                    source = WeightSource(
                        path=fpath.replace("\\", "/"),
                        format=ext,
                        size_mb=round(sz / 1048576, 2),
                    )

                    # 提取元信息
                    self._extract_meta(source)

                    # 推断组件归属
                    source.component = self._infer_component(source)

                    self._sources.append(source)

        self._report.scan_time = round(time.time() - t0, 2)
        self._report.total_files_scanned = len(self._sources)
        self._report.total_size_mb = round(sum(s.size_mb for s in self._sources), 2)

        # 检测重复
        self._detect_duplicates()

        _logger.info(
            "扫描完成: %d 文件, %.1f MB, 耗时 %.1fs",
            self._report.total_files_scanned,
            self._report.total_size_mb,
            self._report.scan_time,
        )
        return self._sources

    def _extract_meta(self, source: WeightSource):
        """提取单个权重文件的元信息"""
        if source.format == ".pt":
            self._extract_pt_meta(source)
        elif source.format == ".safetensors":
            self._extract_safetensors_meta(source)
        elif source.format == ".npz":
            self._extract_npz_meta(source)
        elif source.format == ".npy":
            self._extract_npy_meta(source)

    def _extract_pt_meta(self, source: WeightSource):
        """从 .pt 文件提取元信息（轻量，只读结构不加载全部tensor）"""
        import torch
        try:
            # 对于大文件（>500MB），只读结构信息
            if source.size_mb > 500:
                source.status = "heavy"
                return

            ckpt = torch.load(source.path, map_location="cpu", weights_only=True)
            if not isinstance(ckpt, dict):
                source.status = "unknown_format"
                return

            # 尝试提取 state_dict
            sd = ckpt.get("model_state_dict", ckpt.get("state_dict", None))
            if sd is None:
                # trunk_brain 特殊格式
                sd = ckpt.get("trunk", None)

            if sd is None:
                # [P46-R1] 顶层即 state_dict（过滤 _meta 等元数据）——
                # 与 _load_state_dict 修复对齐，language_bridge.pt 等直接
                # 顶层存 core.*/four_head.* tensor 的 checkpoint 可被识别
                tensor_items = {k: v for k, v in ckpt.items()
                                if isinstance(v, torch.Tensor)}
                if tensor_items:
                    sd = tensor_items

            if sd is not None and isinstance(sd, dict):
                source.keys_count = len(sd)
                source.key_prefixes = self._extract_key_prefixes(sd)
                source.status = "active"
            else:
                source.status = "no_state_dict"

            source.step = ckpt.get("step")
            source.loss = ckpt.get("loss", ckpt.get("train_loss"))

        except Exception as e:
            source.status = "corrupted"
            source.error = str(e)[:100]

    def _extract_safetensors_meta(self, source: WeightSource):
        """从 .safetensors 文件提取元信息"""
        try:
            from safetensors import safe_open
            with safe_open(source.path, framework="pt") as f:
                keys = list(f.keys())
                source.keys_count = len(keys)
                source.key_prefixes = self._extract_key_prefixes(dict.fromkeys(keys, None))
                source.status = "active"
        except ImportError as e:
            _logger.debug("_extract_safetensors_meta 执行失败: %s", e)
            source.status = "no_safetensors_lib"
        except Exception as e:
            source.status = "corrupted"
            source.error = str(e)[:100]

    def _extract_npz_meta(self, source: WeightSource):
        """从 .npz 文件提取元信息"""
        try:
            data = np.load(source.path, allow_pickle=True)
            source.keys_count = len(data.files)
            source.key_prefixes = self._extract_key_prefixes(dict.fromkeys(data.files, None))
            source.status = "active"
        except Exception as e:
            source.status = "corrupted"
            source.error = str(e)[:100]

    def _extract_npy_meta(self, source: WeightSource):
        """从 .npy 文件提取元信息"""
        try:
            arr = np.load(source.path, allow_pickle=True)
            source.keys_count = 1
            source.status = "active"
        except Exception as e:
            source.status = "corrupted"
            source.error = str(e)[:100]

    @staticmethod
    def _extract_key_prefixes(sd: dict) -> List[str]:
        """从 state_dict 提取 key 前缀（命名空间）"""
        prefixes = set()
        for k in list(sd.keys())[:50]:  # 只看前50个
            parts = k.split(".")
            if len(parts) >= 1:
                prefixes.add(parts[0])
        return sorted(prefixes)

    def _infer_component(self, source: WeightSource) -> str:
        """根据路径推断组件归属"""
        path = source.path

        # 检查点
        if "self.assembling.model" in path:
            return "self_assembling_model"
        if "trunk_brain" in path:
            return "trunk_brain"
        if "self_evolving" in path:
            return "self_evolving"

        # 分离权重
        if "weights/separated/" in path:
            parts = path.split("weights/separated/")[1].split("/")
            return parts[0] if parts else ""

        # 迁移权重
        if "weights/migrated/" in path:
            fname = os.path.basename(path)
            return fname.replace(".safetensors", "").replace(".pt", "")

        # 归档
        if "weights/archive/core/" in path:
            return "core_model"
        if "weights/archive/" in path:
            fname = os.path.basename(path)
            return f"archive_{fname.replace('.pt', '').replace('.safetensors', '')}"

        # 模态权重
        if "weights/modal_" in path:
            for modal in ["vision", "audio", "text", "touch"]:
                if f"modal_{modal}" in path:
                    return f"modal_{modal}"

        # 其他
        fname = os.path.basename(path)
        return fname.replace(".pt", "").replace(".safetensors", "").replace(".npz", "")

    def _detect_duplicates(self):
        """检测重复文件（相同大小的文件）"""
        size_groups = defaultdict(list)
        for s in self._sources:
            if s.status in ("active", "heavy"):
                size_groups[s.size_mb].append(s)

        for size_mb, group in size_groups.items():
            if len(group) > 1 and size_mb > 1:  # 1MB以上的重复才标记
                # 保留第一个（按路径排序），其余标记为重复
                group.sort(key=lambda x: x.path)
                for dup in group[1:]:
                    dup.status = "duplicate"
                    dup.duplicate_of = group[0].path
                    # [2026-08-06 P43 执行修复] RefineryReport.duplicates_found 默认 None
                    # （memory/_types.py），直接 += 报 TypeError → 安全累加
                    self._report.duplicates_found = (
                        self._report.duplicates_found or 0) + 1

        # 统计
        self._report.corrupted_found = sum(
            1 for s in self._sources if s.status == "corrupted"
        )

    # ------------------------------------------------------------------
    # Phase 2: 提炼
    # ------------------------------------------------------------------

    def refine(self, output_dir: str = None,
               registry_path: str = None,
               dry_run: bool = False) -> RefineryReport:
        """提炼所有权重：去重+合并+key重映射 → 输出到统一目录。

        Args:
            output_dir: 提炼输出目录
            registry_path: 权重注册表路径
            dry_run: 仅分析，不实际写入

        Returns:
            提炼报告
        """
        t0 = time.time()

        if not os.path.isabs(output_dir):
            output_dir = str(PROJECT_ROOT / output_dir)
        if not registry_path:
            # P327: 优先走配置路由；路由不可用时降级为 configs/common/weights/weight_registry.yaml
            try:
                from common.L3_0_base.config.config_router import get_config_path
                registry_path = get_config_path("weight_registry", required=False)
            except Exception as e:
                _logger.warning("refine 执行失败: %s", e)
                registry_path = None
            if not registry_path:
                registry_path = str(PROJECT_ROOT / "configs" / "weight_registry.yaml")
        elif not os.path.isabs(registry_path):
            registry_path = str(PROJECT_ROOT / registry_path)

        if not self._sources:
            self.scan()

        # 加载注册表（获取 key 重映射规则）
        remappings = self._load_remappings(registry_path)

        # 按组件分组
        by_component: Dict[str, List[WeightSource]] = defaultdict(list)
        for s in self._sources:
            if s.status in ("active",) and s.component:
                by_component[s.component].append(s)

        self._report.components_found = len(by_component)

        for comp_name, sources in sorted(by_component.items()):
            # 按优先级排序
            sources.sort(key=lambda s: self._get_priority(s.path))

            merged_sd = {}
            loaded_count = 0
            skipped_count = 0

            for source in sources:
                try:
                    sd = self._load_state_dict(source)
                    if sd is None:
                        skipped_count += 1
                        continue
                except Exception as e:
                    _logger.warning("加载 %s 失败: %s", source.path, e)
                    skipped_count += 1
                    continue

                # Key 重映射
                remapped_sd = self._remap_keys(sd, remappings)

                # 合并（后加载的覆盖先加载的，即高优先级覆盖低优先级）
                merged_sd.update(remapped_sd)
                loaded_count += 1

            if not merged_sd:
                self._report.skipped_components.append(comp_name)
                _logger.debug("组件 %s 无可用权重", comp_name)
                continue

            # 保存
            if not dry_run:
                comp_dir = os.path.join(output_dir, comp_name)
                os.makedirs(comp_dir, exist_ok=True)
                out_path = os.path.join(comp_dir, "weights.pt")

                import torch
                torch.save(merged_sd, out_path)

                # 保存元信息
                meta = {
                    "component": comp_name,
                    "total_keys": len(merged_sd),
                    "sources_loaded": loaded_count,
                    "sources_skipped": skipped_count,
                    "timestamp": time.time(),
                }
                with open(os.path.join(comp_dir, "metadata.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)

            self._report.refined_components.append(comp_name)
            _logger.info(
                "提炼 %s: %d keys 从 %d 来源 (%d 跳过)",
                comp_name, len(merged_sd), loaded_count, skipped_count,
            )

        # 保存 manifest
        if not dry_run:
            manifest = {
                "refined_at": time.time(),
                "components": self._report.refined_components,
                "total_keys": 0,
            }
            with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)

        self._report.refine_time = round(time.time() - t0, 2)
        self._report.reclaimable_mb = sum(
            s.size_mb for s in self._sources
            if s.status in ("duplicate", "archive")
        )

        _logger.info(
            "提炼完成: %d 组件, %.1fs [%s]",
            len(self._report.refined_components),
            self._report.refine_time,
            ", ".join(self._report.refined_components[:5]),
        )
        return self._report

    def _load_state_dict(self, source: WeightSource) -> Optional[dict]:
        """从权重来源加载 state_dict"""
        import torch

        if source.format == ".pt":
            ckpt = torch.load(source.path, map_location="cpu", weights_only=True)
            if not isinstance(ckpt, dict):
                return None
            # 尝试多种提取路径
            for key in ("model_state_dict", "state_dict", "trunk", "model", "weights"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    return ckpt[key]
            # 如果顶层就是 state_dict（如 step_00000030.pt）
            # [P46-R1] 过滤非 Tensor 元数据（如 _meta dict）——此前含元数据时
            # all(Tensor) 判定失败返回 None，导致合法 state_dict 加载为空
            tensor_items = {k: v for k, v in ckpt.items()
                            if isinstance(v, torch.Tensor)}
            if tensor_items:
                return tensor_items
            return None

        elif source.format == ".safetensors":
            try:
                from safetensors.torch import load_file
                return load_file(source.path)
            except ImportError as e:
                _logger.debug("_load_state_dict 执行失败: %s", e)
                _logger.debug("safetensors 库未安装")
                return None

        elif source.format == ".npz":
            data = np.load(source.path, allow_pickle=True)
            return {k: torch.from_numpy(data[k]) for k in data.files
                    if not k.startswith("_")}

        return None

    def _remap_keys(self, sd: dict, remappings: List[dict]) -> dict:
        """应用 key 重映射规则"""
        if not remappings:
            return sd

        remapped = {}
        for key, tensor in sd.items():
            new_key = key
            for rule in remappings:
                if key.startswith(rule["from_prefix"]):
                    new_key = rule["to_prefix"] + key[len(rule["from_prefix"]):]
                    break
            remapped[new_key] = tensor
        return remapped

    def _load_remappings(self, registry_path: str) -> List[dict]:
        """从注册表加载 key 重映射规则"""
        try:
            import yaml
            with open(registry_path, "r", encoding="utf-8") as f:
                reg = yaml.safe_load(f)
            return reg.get("key_remappings", [])
        except Exception as e:
            _logger.warning("_load_remappings 执行失败: %s", e)
            return []

    @staticmethod
    def _get_priority(path: str) -> int:
        """根据路径返回优先级"""
        for prefix, pri in WeightRefinery.DEFAULT_PRIORITY.items():
            if prefix in path:
                return pri
        return 10

    # ------------------------------------------------------------------
    # Phase 3: 报告
    # ------------------------------------------------------------------

    def report(self) -> str:
        """生成可读报告"""
        if not self._sources:
            self.scan()

        lines = []
        lines.append("=" * 72)
        lines.append("  权重提炼器 — 扫描报告")
        lines.append("=" * 72)

        # 按状态分组
        by_status = defaultdict(list)
        for s in self._sources:
            by_status[s.status].append(s)

        for status in ["active", "heavy", "duplicate", "corrupted", "archive", "legacy"]:
            items = by_status.get(status, [])
            if not items:
                continue
            total_mb = sum(s.size_mb for s in items)
            lines.append(f"\n  [{status}] {len(items)} 文件, {total_mb:.1f} MB")
            for s in sorted(items, key=lambda x: -x.size_mb)[:5]:
                lines.append(f"    {s.path:<55s} {s.size_mb:>7.1f}MB"
                           f"  keys={s.keys_count}  comp={s.component}")

        lines.append(f"\n{'=' * 72}")
        lines.append(f"  总计: {len(self._sources)} 文件, "
                    f"{self._report.total_size_mb:.1f} MB")
        lines.append(f"  活跃: {len(by_status.get('active', []))} "
                    f"| 重复: {self._report.duplicates_found} "
                    f"| 损坏: {self._report.corrupted_found}")
        lines.append(f"  可回收: {(self._report.reclaimable_mb or 0.0):.1f} MB")

        return "\n".join(lines)



    # ------------------------------------------------------------------
    # Phase 4: 参数扩散 — 从源组件（语言模型）迁移权重到其他脑区
    # ------------------------------------------------------------------

    @staticmethod
    def diffuse_parameters(
        source_component,
        target_components: dict,
        strategy: str = "auto",
        dry_run: bool = False,
    ) -> dict:
        """从源组件（如语言模型）扩散参数到目标脑区组件。

        策略：exact（精确匹配）/ projection（投影适配）/ auto（先exact后projection）
        """
        import torch

        source_sd = source_component.state_dict()
        stats = {
            "source_params": len(source_sd),
            "targets": {},
            "exact_copied": 0,
            "projection_applied": 0,
            "skipped": 0,
            "total_params_migrated": 0,
        }

        # 找到最大的源2D矩阵作为投影源（通常是embedding或attention权重）
        largest_source = None
        largest_size = 0
        for name, param in source_sd.items():
            if isinstance(param, torch.Tensor) and param.dim() == 2 and param.numel() > largest_size:
                largest_size = param.numel()
                largest_source = param

        for target_name, target_comp in target_components.items():
            target_stats = {
                "exact_copied": 0,
                "projection_applied": 0,
                "skipped": 0,
                "params_migrated": 0,
            }

            for param_name, target_param in target_comp.named_parameters():
                if not target_param.requires_grad:
                    continue

                target_shape = target_param.shape
                target_numel = target_param.numel()

                # 策略1: 精确匹配
                exact_match = None
                if param_name in source_sd:
                    src_param = source_sd[param_name]
                    if isinstance(src_param, torch.Tensor) and src_param.shape == target_shape:
                        exact_match = src_param

                if exact_match is None:
                    for src_name, src_param in source_sd.items():
                        if (isinstance(src_param, torch.Tensor)
                                and src_param.shape == target_shape
                                and src_name.split('.')[-1] == param_name.split('.')[-1]):
                            exact_match = src_param
                            break

                if exact_match is not None:
                    if not dry_run:
                        with torch.no_grad():
                            target_param.copy_(exact_match.to(target_param.device))
                    target_stats["exact_copied"] += 1
                    target_stats["params_migrated"] += target_numel
                    stats["exact_copied"] += 1
                    stats["total_params_migrated"] += target_numel
                    continue

                # 策略2: 投影初始化（2D矩阵）
                if (strategy in ("projection", "auto")
                        and target_param.dim() == 2
                        and largest_source is not None
                        and target_numel > 100):

                    src_h, src_w = largest_source.shape
                    tgt_h, tgt_w = target_shape

                    with torch.no_grad():
                        # 同步到目标参数的设备
                        target_device = target_param.device
                        src_on_device = largest_source.to(target_device)

                        if tgt_h <= src_h:
                            src_rows = src_on_device[:tgt_h, :]
                        else:
                            repeats = (tgt_h + src_h - 1) // src_h
                            src_rows = src_on_device.repeat(repeats, 1)[:tgt_h, :]

                        if tgt_w <= src_w:
                            migrated = src_rows[:, :tgt_w]
                        else:
                            proj = torch.randn(src_w, tgt_w, device=target_device) / (src_w ** 0.5)
                            migrated = src_rows @ proj

                        target_std = target_param.std()
                        if target_std > 0:
                            migrated = migrated * (target_std / (migrated.std() + 1e-8))

                        if not dry_run:
                            target_param.copy_(migrated)

                    target_stats["projection_applied"] += 1
                    target_stats["params_migrated"] += target_numel
                    stats["projection_applied"] += 1
                    stats["total_params_migrated"] += target_numel
                    continue

                target_stats["skipped"] += 1
                stats["skipped"] += 1

            stats["targets"][target_name] = target_stats

        return stats





