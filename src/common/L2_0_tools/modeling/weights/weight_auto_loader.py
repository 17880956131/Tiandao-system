# -*- coding: utf-8 -*-
"""
P308: 权重自动检测与加载器
系统启动时自动扫描checkpoint，检测兼容性，尝试加载或迁移。
"""
import os
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import torch
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from common.L1_0_definitions.strict_init import handle_init_error
logger = logging.getLogger(__name__)


# [P494 五十二轮] weight_auto_loader 已回退直载（不入池）：
# 池化大 checkpoint 缓存驻留导致全装配 OOM 无声退出；重复装载已由
# checkpoint_loading_mixin 主装配池化（checkpoint_loading_mixin._load_checkpoint
# 走 common.L5_0_core.loading_pool，pool_key="checkpoint"）覆盖，稳定复验通过。


class WeightAutoLoader:
    """权重自动检测与加载器

    功能：
    1. 扫描checkpoint目录
    2. 检测架构兼容性
    3. 自动加载兼容的checkpoint
    4. 尝试迁移不兼容的checkpoint
    """

    def __init__(self, checkpoint_root: str = path_canon.canonicalize("data/checkpoints"),
                 third_party_root: str = path_canon.canonicalize("data/models")):
        self.checkpoint_root = Path(checkpoint_root)
        self.third_party_root = Path(third_party_root)
        self._scan_results = {}

    def scan_checkpoints(self) -> List[Dict[str, Any]]:
        """扫描所有checkpoint目录

        Returns:
            checkpoint信息列表
        """
        results = []
        if not self.checkpoint_root.exists():
            logger.warning("Checkpoint目录不存在: %s", self.checkpoint_root)
            return results

        # 扫描components_20格式
        comp_dir = self.checkpoint_root / "whole_brain_joint" / "components_20"
        if comp_dir.exists():
            components = self._scan_components_20(comp_dir)
            results.extend(components)

        # 扫描p165_trained格式
        p165_dir = self.checkpoint_root / "p165_trained"
        if p165_dir.exists():
            p165 = self._scan_p165(p165_dir)
            results.extend(p165)

        # 扫描其他目录
        for item in self.checkpoint_root.iterdir():
            if item.is_dir() and item.name not in ["whole_brain_joint", "p165_trained", "archive"]:
                ckpts = self._scan_generic(item)
                results.extend(ckpts)

        # 扫描第三方模型（GGUF/safetensors/PyTorch）
        third_party = self._scan_third_party_models()
        results.extend(third_party)

        self._scan_results = {r["name"]: r for r in results}
        logger.info("扫描到 %d 个权重文件（checkpoint %d + 第三方 %d）",
                   len(results), len(results) - len(third_party), len(third_party))
        for r in results:
            logger.info("  - %s: %s, %.1fMB, %d参数",
                       r["name"], r["format"], r["size_mb"], r["param_count"])
        return results

    def _scan_components_20(self, dir_path: Path) -> List[Dict]:
        """扫描components_20格式"""
        results = []
        component_files = {}
        for f in dir_path.glob("component_*.pt"):
            # 解析组件名
            name = f.stem.replace("component_", "")
            # 处理分片 component_00_language_region__part000
            if "__part" in name:
                base_name = name.split("__part")[0]
                if base_name not in component_files:
                    component_files[base_name] = []
                component_files[base_name].append(f)
            else:
                component_files[name] = [f]

        for comp_name, files in component_files.items():
            total_size = sum(f.stat().st_size for f in files)
            # 尝试加载第一个文件获取参数数量
            param_count = 0
            arch_version = "unknown"
            try:
                # [P494 五十二轮] 扫描探测：一次性只读探测（不入池，避免大 checkpoint 缓存驻留）
                ckpt = torch.load(files[0], map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    param_count = len(ckpt)
                    # 检测架构版本
                    keys = list(ckpt.keys())
                    if any("core_encoder" in k for k in keys):
                        arch_version = "v1_24layer_core_encoder"
                    elif any("cognitive_layer" in k for k in keys):
                        arch_version = "v2_12layer_cognitive"
                    else:
                        arch_version = "unknown"
            except Exception as e:  # noqa: BLE001
                handle_init_error("weight_auto_loader", e, logger=logger)
                logger.debug("加载checkpoint失败 %s: %s", comp_name, e)

            results.append({
                "name": f"components_20/{comp_name}",
                "format": "components_20",
                "files": [str(f) for f in files],
                "size_mb": total_size / 1024 / 1024,
                "param_count": param_count,
                "arch_version": arch_version,
                "component": comp_name,
            })
        return results

    def _scan_p165(self, dir_path: Path) -> List[Dict]:
        """扫描p165_trained格式"""
        results = []
        for subdir in dir_path.iterdir():
            if subdir.is_dir():
                files = list(subdir.glob("*.pt"))
                if files:
                    total_size = sum(f.stat().st_size for f in files)
                    param_count = 0
                    try:
                        # [P494 五十二轮] 扫描探测：一次性只读探测（不入池）
                        ckpt = torch.load(files[0], map_location="cpu", weights_only=False)
                        if isinstance(ckpt, dict):
                            param_count = len(ckpt)
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("weight_auto_loader", e, logger=logger)
                        logger.warning("_scan_p165 操作失败: %s", e)
                    results.append({
                        "name": f"p165/{subdir.name}",
                        "format": "p165_sharded",
                        "files": [str(f) for f in files],
                        "size_mb": total_size / 1024 / 1024,
                        "param_count": param_count,
                        "arch_version": "p165",
                        "component": subdir.name,
                    })
        return results

    def _scan_generic(self, dir_path: Path) -> List[Dict]:
        """扫描通用格式"""
        results = []
        for f in dir_path.glob("*.pt"):
            try:
                # [P494 五十二轮] 扫描探测：一次性只读探测（不入池）
                ckpt = torch.load(f, map_location="cpu", weights_only=False)
                param_count = len(ckpt) if isinstance(ckpt, dict) else 0
                results.append({
                    "name": f"{dir_path.name}/{f.stem}",
                    "format": "single_pt",
                    "files": [str(f)],
                    "size_mb": f.stat().st_size / 1024 / 1024,
                    "param_count": param_count,
                    "arch_version": "unknown",
                    "component": f.stem,
                })
            except Exception as e:  # noqa: BLE001
                handle_init_error("weight_auto_loader", e, logger=logger)
                logger.warning("_scan_generic 操作失败: %s", e)
        return results

    def check_compatibility(self, checkpoint_info: Dict, model: torch.nn.Module) -> Dict:
        """检测checkpoint与模型的兼容性

        Args:
            checkpoint_info: checkpoint信息
            model: 当前模型

        Returns:
            兼容性报告
        """
        model_params = {n: p.shape for n, p in model.named_parameters()}

        # 加载checkpoint参数名
        ckpt_params = set()
        try:
            for f in checkpoint_info["files"]:
                # [P494 五十二轮] 兼容探测：一次性只读探测（不入池）
                ckpt = torch.load(f, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    ckpt_params.update(ckpt.keys())
        except Exception as e:  # noqa: BLE001
            handle_init_error("weight_auto_loader", e, logger=logger)
            return {"compatible": False, "reason": f"加载失败: {e}"}

        common = model_params.keys() & ckpt_params
        only_model = model_params.keys() - ckpt_params
        only_ckpt = ckpt_params - model_params.keys()

        # 计算形状匹配
        shape_match = 0
        shape_mismatch = 0
        for name in common:
            if name in model_params:
                # 需要获取checkpoint中的形状
                pass  # 简化处理，后续完善

        compatibility = len(common) / max(len(model_params), 1) * 100

        return {
            "compatible": compatibility > 80,
            "compatibility_ratio": compatibility,
            "common_params": len(common),
            "model_params": len(model_params),
            "checkpoint_params": len(ckpt_params),
            "only_model": len(only_model),
            "only_checkpoint": len(only_ckpt),
            "arch_version": checkpoint_info.get("arch_version", "unknown"),
        }

    def load_checkpoint(self, checkpoint_info: Dict, model: torch.nn.Module,
                       strict: bool = False) -> Tuple[bool, Dict]:
        """加载checkpoint到模型

        Args:
            checkpoint_info: checkpoint信息
            model: 目标模型
            strict: 是否严格加载

        Returns:
            (是否成功, 加载报告)
        """
        # 合并所有分片
        merged_sd = {}
        for f in checkpoint_info["files"]:
            try:
                # [P494 五十二轮] 装配装载：直载（不入池——池化大 checkpoint 缓存驻留导致
                # 全装配 OOM 无声退出；重复装载已由 checkpoint_loading_mixin 主装配池化覆盖）
                ckpt = torch.load(f, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    for k, v in ckpt.items():
                        if isinstance(v, list):
                            merged_sd[k] = torch.from_numpy(np.array(v))
                        elif isinstance(v, np.ndarray):
                            merged_sd[k] = torch.from_numpy(v)
                        elif isinstance(v, torch.Tensor):
                            merged_sd[k] = v
                        else:
                            merged_sd[k] = v
            except Exception as e:  # noqa: BLE001
                handle_init_error("weight_auto_loader", e, logger=logger)
                logger.warning("加载分片失败 %s: %s", f, e)

        if not merged_sd:
            return False, {"reason": "无有效参数"}

        # 过滤匹配的参数
        model_keys = set(n for n, _ in model.named_parameters())
        filtered_sd = {k: v for k, v in merged_sd.items() if k in model_keys}

        if not filtered_sd:
            return False, {"reason": "无匹配参数", "merged_params": len(merged_sd)}

        # 尝试加载
        try:
            missing, unexpected = model.load_state_dict(filtered_sd, strict=strict)
            loaded_params = sum(v.numel() for v in filtered_sd.values() if hasattr(v, 'numel'))
            total_params = sum(p.numel() for p in model.parameters())
            return True, {
                "loaded_params": len(filtered_sd),
                "loaded_elements": loaded_params,
                "total_elements": total_params,
                "load_ratio": loaded_params / total_params * 100,
                "missing": len(missing),
                "unexpected": len(unexpected),
            }
        except Exception as e:  # noqa: BLE001
            handle_init_error("weight_auto_loader", e, logger=logger)
            return False, {"reason": f"加载失败: {e}"}

    def _scan_third_party_models(self) -> List[Dict[str, Any]]:
        """扫描第三方模型目录（GGUF/safetensors/PyTorch）

        Returns:
            第三方模型信息列表
        """
        results = []
        if not self.third_party_root.exists():
            return results

        # 支持的格式
        supported_exts = {'.gguf', '.safetensors', '.pt', '.pth', '.bin', '.ckpt'}

        for ext in supported_exts:
            for fpath in self.third_party_root.rglob(f"*{ext}"):
                if fpath.is_file():
                    try:
                        size_mb = fpath.stat().st_size / (1024 * 1024)
                        # 跳过mmproj文件（多模态投影，不是主模型）
                        if 'mmproj' in fpath.name.lower():
                            continue
                        results.append({
                            "name": f"third_party/{fpath.stem}",
                            "path": str(fpath),
                            "format": ext.lstrip('.'),
                            "size_mb": round(size_mb, 1),
                            "param_count": 0,  # 延迟加载时计算
                            "is_checkpoint": False,
                            "is_third_party": True,
                        })
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("weight_auto_loader", e, logger=logger)
                        logger.debug("扫描第三方模型失败 %s: %s", fpath, e)

        return results

    def auto_load(self, model: torch.nn.Module, component_name: Optional[str] = None) -> Dict:
        """自动检测并加载最匹配的checkpoint

        Args:
            model: 目标模型
            component_name: 指定组件名（可选）

        Returns:
            加载结果报告
        """
        # 扫描checkpoint
        if not self._scan_results:
            self.scan_checkpoints()

        best_match = None
        best_ratio = 0

        # 查找最匹配的checkpoint
        for name, info in self._scan_results.items():
            if component_name and component_name not in name:
                continue
            compat = self.check_compatibility(info, model)
            if compat["compatibility_ratio"] > best_ratio:
                best_ratio = compat["compatibility_ratio"]
                best_match = (name, info, compat)

        if not best_match:
            return {"status": "no_checkpoint", "message": "未找到匹配的checkpoint"}

        name, info, compat = best_match
        logger.info("最佳匹配: %s (兼容性: %.1f%%)", name, best_ratio)

        if best_ratio < 10:
            return {
                "status": "incompatible",
                "checkpoint": name,
                "compatibility": best_ratio,
                "message": "架构不兼容，需要权重迁移",
                "arch_version": info.get("arch_version"),
            }

        # 尝试加载
        success, report = self.load_checkpoint(info, model)
        report["checkpoint"] = name
        report["compatibility"] = best_ratio

        if success:
            logger.info("加载成功: %s, 加载比例: %.1f%%", name, report.get("load_ratio", 0))
            report["status"] = "loaded"
        else:
            logger.warning("加载失败: %s, %s", name, report.get("reason"))
            report["status"] = "load_failed"

        return report


# 全局单例
_weight_auto_loader = None

def get_weight_auto_loader(checkpoint_root: str = path_canon.canonicalize("data/checkpoints"),
                          third_party_root: str = path_canon.canonicalize("data/models")) -> WeightAutoLoader:
    """获取权重自动加载器单例"""
    global _weight_auto_loader
    if _weight_auto_loader is None:
        _weight_auto_loader = WeightAutoLoader(checkpoint_root, third_party_root)
    return _weight_auto_loader

