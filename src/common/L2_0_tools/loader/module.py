# -*- coding: utf-8 -*-
"""
ModuleAwareWeightLoader — 模块化权重加载器 v1.0

核心问题：
  子模块会动态变化（替换/删除/升级），直接加载旧权重会报错。
  需要一个智能的权重加载器，能处理模块兼容性。

解决方案：
  1. 权重版本标签：每个checkpoint包含模块版本信息
  2. 渐进式加载：只加载能匹配的权重键
  3. 模块接口注册：记录每个模块的输入输出接口
  4. 容错加载：strict=False + 详细的兼容性报告

架构：
  ┌──────────────────────────────────────────────────────────────┐
  │  ModuleAwareWeightLoader                                    │
  │                                                              │
  │  ├── ModuleRegistry (模块注册表)                            │
  │  │   ├── 模块ID → 模块信息(版本/接口/参数形状)              │
  │  │   └── 模块ID → 旧版本ID (兼容映射)                      │
  │  │                                                            │
  │  ├── VersionManager (版本管理)                              │
  │  │   ├── get_module_version() → 版本号                     │
  │  │   ├── is_compatible(v1, v2) → bool                    │
  │  │   └── migrate_weights(state_dict, from_ver, to_ver)      │
  │  │                                                            │
  │  └── SmartLoader (智能加载)                                 │
  │      ├── load_compatible(source, target) → 兼容性报告       │
  │      ├── load_partial(state_dict, module, strict=False)      │
  │      └── validate_after_load(module, state_dict)            │
  └──────────────────────────────────────────────────────────────┘

使用：
  loader = ModuleAwareWeightLoader()
  loader.register_module("triple_verification", version="1.2.0", ...)
  report = loader.load_compatible(checkpoint_path, target_module)
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Callable

from ._types import CompatibilityLevel, CheckpointInfo, LoadReport, ModuleInfo

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None

logger = logging.getLogger("ModuleAwareWeightLoader")
_l = logging.getLogger(__name__)


class LoaderModuleRegistry(ToolBase):
    """模块注册表"""
    
    _instance: Optional["ModuleRegistry"] = None
    
    def __init__(self):
        self._modules: Dict[str, ModuleInfo] = {}
        self._version_map: Dict[str, Dict[str, str]] = {}  # module_id → {old_ver: new_ver}
    
    @classmethod
    def get_instance(cls) -> "ModuleRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def register(self, module_id: str, version: str = "1.0.0",
                 module_type: str = "unknown", **kwargs) -> ModuleInfo:
        """注册模块"""
        info = ModuleInfo(
            module_id=module_id,
            version=version,
            module_type=module_type,
            **kwargs
        )
        self._modules[module_id] = info
        logger.info("[注册] 模块=%s 版本=%s 类型=%s", module_id, version, module_type)
        return info
    
    def get(self, module_id: str) -> Optional[ModuleInfo]:
        """获取模块信息"""
        return self._modules.get(module_id)
    
    def get_version(self, module_id: str) -> str:
        """获取模块版本"""
        info = self._modules.get(module_id)
        return info.version if info else "unknown"
    
    def set_version_compatibility(self, module_id: str,
                                   compatible_versions: Dict[str, str]):
        """设置版本兼容性映射"""
        self._version_map[module_id] = compatible_versions
    
    def get_compatible_version(self, module_id: str, checkpoint_version: str) -> str:
        """获取兼容的版本号"""
        if module_id not in self._version_map:
            return checkpoint_version
        
        compat_map = self._version_map[module_id]
        return compat_map.get(checkpoint_version, checkpoint_version)
    
    def is_compatible(self, module_id: str, v1: str, v2: str) -> bool:
        """检查两个版本是否兼容"""
        info = self._modules.get(module_id)
        if not info:
            return v1 == v2
        
        if v1 == v2:
            return True
        
        compat = info.compatible_versions
        if not compat:
            return False
        
        return v1 in compat or v2 in compat


class VersionManager(ToolBase):
    """版本管理"""
    
    @staticmethod
    def parse_version(version: str) -> Tuple[int, int, int]:
        """解析版本号"""
        try:
            parts = version.split(".")
            return (int(parts[0]), int(parts[1]), int(parts[2]))
        except Exception:
            return (0, 0, 0)
    
    @staticmethod
    def compare_versions(v1: str, v2: str) -> int:
        """比较版本号: -1(v1<v2), 0(=), 1(v1>v2)"""
        p1 = VersionManager.parse_version(v1)
        p2 = VersionManager.parse_version(v2)
        
        for a, b in zip(p1, p2):
            if a < b:
                return -1
            elif a > b:
                return 1
        return 0
    
    @staticmethod
    def is_compatible(v1: str, v2: str, level: str = "minor") -> bool:
        """检查版本兼容性"""
        p1 = VersionManager.parse_version(v1)
        p2 = VersionManager.parse_version(v2)
        
        if level == "major":
            return p1[0] == p2[0]
        elif level == "minor":
            return p1[0] == p2[0] and p1[1] == p2[1]
        elif level == "patch":
            return v1 == v2
        else:
            return True


class SmartLoader(ToolBase):
    """智能加载器"""
    
    def __init__(self, registry: Optional[ModuleRegistry] = None):
        self.registry = registry or ModuleRegistry.get_instance()
        self._load_hooks: Dict[str, Callable] = {}
        self._validate_hooks: Dict[str, Callable] = {}
    
    def register_load_hook(self, module_id: str, hook: Callable):
        """注册加载钩子"""
        self._load_hooks[module_id] = hook
    
    def register_validate_hook(self, module_id: str, hook: Callable):
        """注册验证钩子"""
        self._validate_hooks[module_id] = hook
    
    def load_compatible(self, checkpoint: Dict[str, Any],
                        target_module: Any,
                        module_id: str = "unknown") -> LoadReport:
        """加载兼容的权重"""
        report = LoadReport(success=False, compatibility=CompatibilityLevel.UNKNOWN)
        
        if not _HAS_TORCH:
            report.errors.append("PyTorch不可用")
            return report
        
        try:
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            target_state = target_module.state_dict()
            
            missing_keys = []
            unexpected_keys = []
            shape_mismatch = []
            
            for key in list(state_dict.keys()):
                if key not in target_state:
                    unexpected_keys.append(key)
            
            matched = {}
            for key, target_tensor in target_state.items():
                if key not in state_dict:
                    missing_keys.append(key)
                else:
                    source_tensor = state_dict[key]
                    if source_tensor.shape != target_tensor.shape:
                        shape_mismatch.append((key, source_tensor.shape, target_tensor.shape))
                        report.warnings.append(f"形状不匹配 {key}: {source_tensor.shape} vs {target_tensor.shape}")
                    else:
                        matched[key] = source_tensor
            
            report.matched_keys = list(matched.keys())
            report.missing_keys = missing_keys
            report.unexpected_keys = unexpected_keys
            report.shape_mismatch = shape_mismatch
            
            if len(matched) == len(target_state) and not shape_mismatch:
                report.compatibility = CompatibilityLevel.PERFECT
                report.success = True
            elif len(matched) > 0:
                report.compatibility = CompatibilityLevel.PARTIAL
                report.success = True
            else:
                report.compatibility = CompatibilityLevel.INCOMPATIBLE
            
            if report.success and matched:
                missing, unexpected = target_module.load_state_dict(matched, strict=False)
                report.matched_keys = [k for k in matched.keys()]
                if missing:
                    report.missing_keys.extend([str(k) for k in missing])
                if unexpected:
                    report.unexpected_keys.extend([str(k) for k in unexpected])
            
            hook = self._load_hooks.get(module_id)
            if hook and report.success:
                try:
                    hook(target_module, matched)
                except Exception as e:
                    report.warnings.append(f"加载钩子执行失败: {e}")
            
            if report.success:
                logger.info("[加载] %s: %s", module_id, report.summary())
            else:
                logger.error("[加载] %s: %s", module_id, report.summary())
        
        except Exception as e:
            report.errors.append(f"加载失败: {e}")
            logger.error("[加载] %s 失败: %s", module_id, e)
        
        return report
    
    def validate_after_load(self, module: Any, state_dict: Dict[str, Any],
                            module_id: str = "unknown") -> List[str]:
        """加载后验证"""
        warnings = []
        
        hook = self._validate_hooks.get(module_id)
        if hook:
            try:
                result = hook(module, state_dict)
                if result:
                    warnings.extend(result if isinstance(result, list) else [result])
            except Exception as e:
                warnings.append(f"验证钩子失败: {e}")
        
        module_info = self.registry.get(module_id)
        if module_info and module_info.param_shapes:
            for name, param in module.named_parameters():
                expected_shape = module_info.param_shapes.get(name)
                if expected_shape and param.shape != expected_shape:
                    warnings.append(f"参数 {name} 形状异常: {param.shape} vs 预期 {expected_shape}")
        
        return warnings


class L2ModuleAwareWeightLoader(ToolBase):
    """模块感知权重加载器 (主类)"""
    
    _instance: Optional["ModuleAwareWeightLoader"] = None
    
    def __init__(self):
        self.registry = ModuleRegistry.get_instance()
        self.version_manager = VersionManager()
        self.smart_loader = SmartLoader(self.registry)
        self._checkpoints_cache: Dict[str, CheckpointInfo] = {}
        self._load_history: List[LoadReport] = []
    
    @classmethod
    def get_instance(cls) -> "ModuleAwareWeightLoader":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """重置单例（测试用）"""
        cls._instance = None
    
    # ── 模块注册 ──
    
    def register_module(self, module_id: str, version: str = "1.0.0",
                       module_type: str = "unknown",
                       input_dim: Optional[int] = None,
                       output_dim: Optional[int] = None,
                       **kwargs) -> ModuleInfo:
        """注册模块"""
        info = self.registry.register(
            module_id=module_id,
            version=version,
            module_type=module_type,
            input_dim=input_dim,
            output_dim=output_dim,
            **kwargs
        )
        
        if input_dim and output_dim:
            compatible = self._guess_compatible_versions(version)
            info.compatible_versions = compatible
            self.registry.set_version_compatibility(module_id, compatible)
        
        return info
    
    def _guess_compatible_versions(self, version: str) -> Dict[str, str]:
        """猜测兼容版本"""
        p = VersionManager.parse_version(version)
        compatible = {}
        
        for patch in range(p[2] + 1):
            v = f"{p[0]}.{p[1]}.{patch}"
            compatible[v] = v
        
        if p[2] > 0:
            compatible[f"{p[0]}.{p[1]}.{p[2]-1}"] = version
        
        return compatible
    
    def register_from_module(self, module: Any, module_id: str,
                            version: str = "1.0.0") -> ModuleInfo:
        """从实际模块注册"""
        param_shapes = {}
        for name, param in module.named_parameters():
            param_shapes[name] = tuple(param.shape)
        
        return self.register_module(
            module_id=module_id,
            version=version,
            module_type=type(module).__name__,
            param_shapes=param_shapes
        )
    
    # ── Checkpoint 操作 ──
    
    def load_checkpoint_info(self, path: str) -> Optional[CheckpointInfo]:
        """加载checkpoint信息"""
        if path in self._checkpoints_cache:
            return self._checkpoints_cache[path]
        
        if not _HAS_TORCH or not os.path.exists(path):
            return None
        
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            
            info = CheckpointInfo(
                path=path,
                version=checkpoint.get("version", "unknown"),
                module_versions=checkpoint.get("module_versions", {}),
                total_params=checkpoint.get("total_params", 0),
                timestamp=checkpoint.get("timestamp", os.path.getmtime(path)),
                metadata=checkpoint.get("metadata", {})
            )
            
            self._checkpoints_cache[path] = info
            return info
        
        except Exception as e:
            logger.warning("[Checkpoint] 加载失败 %s: %s", path, e)
            return None
    
    def save_checkpoint(self, path: str, modules: Dict[str, Any],
                        metadata: Optional[Dict[str, Any]] = None,
                        version: str = "1.0.0") -> bool:
        """保存checkpoint（包含版本信息）"""
        if not _HAS_TORCH:
            return False
        
        try:
            state_dict = {}
            module_versions = {}
            
            for module_id, module in modules.items():
                module_state = module.state_dict()
                for k, v in module_state.items():
                    state_dict[f"{module_id}.{k}"] = v
                
                module_ver = self.registry.get_version(module_id)
                module_versions[module_id] = module_ver
            
            checkpoint = {
                "version": version,
                "module_versions": module_versions,
                "model_state_dict": state_dict,
                "total_params": sum(v.numel() for v in state_dict.values()),
                "timestamp": time.time(),
                "metadata": metadata or {}
            }
            
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(checkpoint, path)
            
            self._checkpoints_cache[path] = CheckpointInfo(
                path=path,
                version=version,
                module_versions=module_versions,
                total_params=checkpoint["total_params"],
                timestamp=checkpoint["timestamp"]
            )
            
            logger.info("[保存] Checkpoint已保存: %s (%d参数)", path, checkpoint["total_params"])
            return True
        
        except Exception as e:
            logger.error("[保存] Checkpoint保存失败 %s: %s", path, e)
            return False
    
    # ── 智能加载 ──
    
    def load_module_weights(self, checkpoint_path: str,
                           module: Any,
                           module_id: str,
                           ignore_missing: bool = True) -> LoadReport:
        """加载单个模块的权重"""
        checkpoint_info = self.load_checkpoint_info(checkpoint_path)
        
        if checkpoint_info is None:
            report = LoadReport(
                success=False,
                compatibility=CompatibilityLevel.UNKNOWN,
                errors=[f"无法加载checkpoint: {checkpoint_path}"]
            )
            self._load_history.append(report)
            return report
        
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_state = checkpoint.get("model_state_dict", checkpoint)
        
        module_prefix = f"{module_id}."
        filtered_state = {
            k.replace(module_prefix, ""): v
            for k, v in checkpoint_state.items()
            if k.startswith(module_prefix)
        }
        
        if not filtered_state:
            filtered_state = checkpoint_state
        
        checkpoint_with_filtered = {"model_state_dict": filtered_state}
        
        report = self.smart_loader.load_compatible(
            checkpoint_with_filtered,
            module,
            module_id
        )
        
        if ignore_missing and report.missing_keys:
            report.warnings.append(f"忽略缺失的 {len(report.missing_keys)} 个参数")
        
        self._load_history.append(report)
        return report
    
    def load_multiple_modules(self, checkpoint_path: str,
                              modules: Dict[str, Any]) -> Dict[str, LoadReport]:
        """加载多个模块的权重"""
        checkpoint_info = self.load_checkpoint_info(checkpoint_path)
        
        if checkpoint_info is None:
            return {mid: LoadReport(
                success=False,
                compatibility=CompatibilityLevel.UNKNOWN,
                errors=[f"无法加载checkpoint: {checkpoint_path}"]
            ) for mid in modules}
        
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        full_state = checkpoint.get("model_state_dict", checkpoint)
        
        reports = {}
        for module_id, module in modules.items():
            module_prefix = f"{module_id}."
            filtered_state = {
                k.replace(module_prefix, ""): v
                for k, v in full_state.items()
                if k.startswith(module_prefix)
            }
            
            if not filtered_state:
                filtered_state = full_state
            
            checkpoint_for_module = {"model_state_dict": filtered_state}
            
            report = self.smart_loader.load_compatible(
                checkpoint_for_module,
                module,
                module_id
            )
            reports[module_id] = report
        
        return reports
    
    # ── 兼容性检查 ──
    
    def check_compatibility(self, checkpoint_path: str,
                            module_id: str) -> CompatibilityLevel:
        """检查checkpoint与模块的兼容性"""
        checkpoint_info = self.load_checkpoint_info(checkpoint_path)
        
        if checkpoint_info is None:
            return CompatibilityLevel.UNKNOWN
        
        checkpoint_version = checkpoint_info.module_versions.get(module_id, "unknown")
        current_version = self.registry.get_version(module_id)
        
        if checkpoint_version == current_version:
            return CompatibilityLevel.PERFECT
        
        if self.registry.is_compatible(module_id, checkpoint_version, current_version):
            return CompatibilityLevel.PARTIAL
        
        return CompatibilityLevel.INCOMPATIBLE
    
    def get_best_checkpoint(self, checkpoint_dir: str,
                           module_id: str,
                           pattern: str = "*.pt") -> Optional[str]:
        """获取最佳checkpoint"""
        if not os.path.isdir(checkpoint_dir):
            return None
        
        candidates = []
        for fname in os.listdir(checkpoint_dir):
            if not fname.endswith(".pt"):
                continue
            
            path = os.path.join(checkpoint_dir, fname)
            compat = self.check_compatibility(path, module_id)
            
            if compat != CompatibilityLevel.INCOMPATIBLE:
                candidates.append((path, compat))
        
        candidates.sort(key=lambda x: (
            0 if x[1] == CompatibilityLevel.PERFECT else 1,
            -os.path.getmtime(x[0])
        ))
        
        return candidates[0][0] if candidates else None
    
    # ── 历史记录 ──
    
    def get_load_history(self) -> List[LoadReport]:
        """获取加载历史"""
        return self._load_history
    
    def get_success_rate(self) -> float:
        """获取成功率"""
        if not self._load_history:
            return 0.0
        success = sum(1 for r in self._load_history if r.success)
        return success / len(self._load_history)


def get_weight_loader() -> ModuleAwareWeightLoader:
    """获取权重加载器单例"""
    return ModuleAwareWeightLoader.get_instance()


def register_module(module_id: str, version: str = "1.0.0", **kwargs) -> ModuleInfo:
    """便捷函数：注册模块"""
    return get_weight_loader().register_module(module_id, version, **kwargs)


def load_module_weights(checkpoint_path: str, module: Any,
                       module_id: str, **kwargs) -> LoadReport:
    """便捷函数：加载模块权重"""
    return get_weight_loader().load_module_weights(
        checkpoint_path, module, module_id, **kwargs
    )


def save_checkpoint(path: str, modules: Dict[str, Any],
                   **kwargs) -> bool:
    """便捷函数：保存checkpoint"""
    return get_weight_loader().save_checkpoint(path, modules, **kwargs)
