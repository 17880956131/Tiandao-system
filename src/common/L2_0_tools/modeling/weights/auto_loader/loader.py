# -*- coding: utf-8 -*-
"""
权重自动扫描加载器 — 扫 data/weights/*.npy → 匹配架构参数 → 自动加载

不依赖 HuggingFace / torch.hub / 网络。纯本地文件扫描 + 形状匹对。

用法:
  model = EnhancedFourHeadAttention(d_model=512, d_k=64, num_heads=8)
  loader = WeightAutoLoader(model)
  report = loader.scan_and_load("data/weights/")
  # → 匹配到的自动加载进 model.state_dict()
  # → 没匹配到的打印 "哪些权重文件对不上哪些参数"

支持:
  - .npy / .npz 文件
  - 文件名模糊匹配: "wq.npy" → "W_QKV.weight" (fuzzy)
  - 形状验证: (512,512) != (256,256) → 报错跳过
  - 分片权重目录: cognitive_matrix/part_0000.npy → 自动拼接后匹对
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import logging
from common.L1_0_definitions.brand import get_logger
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ._types import MatchResult, ScanReport

logger = logging.getLogger("WeightAutoLoader")


class WeightAutoLoader(ToolBase):
    """扫描权重目录 → 模糊匹配参数名 → 自动加载 → 形状验证"""

    # 文件名到参数名的模糊映射表 (可扩展)
    _NAME_MAP: Dict[str, str] = {
        "wqkv": "W_QKV",
        "w_qkv": "W_QKV",
        "qkv_weight": "W_QKV",
        "wi": "W_I",
        "w_i": "W_I",
        "intent_weight": "W_I",
        "out_proj": "out_proj",
        "output_projection": "out_proj",
        "norm": "norm",
        "layer_norm": "norm",
        "attention": "W_QKV",
        "query": "W_QKV",
        "key": "W_QKV",
        "value": "W_QKV",
        "ff1": "ff1",
        "ff2": "ff2",
        "embedding": "embed",
        "lm_head": "lm_head",
    }

    def __init__(self, model: Any, weight_dir: str = path_canon.canonicalize("data/weights")):
        self.model = model
        self.weight_dir = Path(weight_dir)
        self._param_shapes: Dict[str, Tuple[int, ...]] = {}

    # ══════ 主流程 ══════

    def scan_and_load(self, directory: Optional[str] = None) -> ScanReport:
        """
        扫描目录下所有 .npy/.npz → 模糊匹配模型参数 → 自动加载。

        Returns: ScanReport (匹配结果 / 未匹配文件 / 未填充参数)
        """
        d = Path(directory) if directory else self.weight_dir
        files = self._scan_files(d)
        params = self._get_param_shapes()

        report = ScanReport(
            total_files=len(files),
            total_params=len(params),
        )

        used_params: Set[str] = set()
        used_files: Set[str] = set()

        # 第一轮: 精确文件名匹配
        for fname, full_path in files:
            matched = self._match_exact(fname, full_path, params)
            if matched:
                used_params.add(matched.param_name)
                used_files.add(fname)
                if matched.loaded:
                    report.matched.append(matched)
                else:
                    report.shape_mismatch.append(matched)

        # 第二轮: 模糊匹配 (对于剩余文件)
        remaining_files = [(n, p) for n, p in files if n not in used_files]
        remaining_params = {
            k: v for k, v in params.items() if k not in used_params
        }

        for fname, full_path in remaining_files:
            matched = self._match_fuzzy(fname, full_path, remaining_params)
            if matched:
                used_params.add(matched.param_name)
                used_files.add(fname)
                if matched.loaded:
                    report.matched.append(matched)
                else:
                    report.shape_mismatch.append(matched)

        # 收集未匹配的
        report.unmatched_files = [
            n for n, _ in files if n not in used_files
        ]
        report.unmatched_params = [
            k for k in params if k not in used_params
        ]

        return report

    def load_single(self, param_name: str, file_path: str) -> bool:
        """明确指定: 把某个文件加载到某个参数"""
        arr = self._load_array(Path(file_path))
        if arr is None:
            return False

        params = self._get_param_shapes()
        expected = params.get(param_name)
        if expected is None:
            logger.warning("Unknown param: %s", param_name)
            return False

        return self._set_param(param_name, arr, expected)

    # ══════ 扫描 ══════

    def _scan_files(self, directory: Path) -> List[Tuple[str, Path]]:
        result: List[Tuple[str, Path]] = []
        for ext in ("*.npy", "*.npz"):
            for f in directory.rglob(ext):
                result.append((f.name, f))
        # Also scan sharded directories
        for shard_dir in directory.glob("**/metadata.json"):
            parent = shard_dir.parent
            if parent.name.startswith("part_"):
                continue
            result.append((f"{parent.name}(sharded)", parent))
        return sorted(result, key=lambda x: x[0])

    def _get_param_shapes(self) -> Dict[str, Tuple[int, ...]]:
        if self._param_shapes:
            return self._param_shapes

        if self.model is None:
            logger.debug("WeightAutoLoader: model=None, skip parameter introspection (scan-only mode)")
            return self._param_shapes

        try:
            for name, param in self.model.named_parameters():
                self._param_shapes[name] = tuple(param.shape)
        except Exception:
            try:
                for name, val in self.model.state_dict().items():
                    self._param_shapes[name] = tuple(val.shape)
            except Exception:
                logger.debug("WeightAutoLoader: model does not expose named_parameters() or state_dict()")

        return self._param_shapes

    # ══════ 匹配 ══════

    def _match_exact(self, fname: str, full_path: Path,
                     params: Dict[str, Tuple[int, ...]]) -> Optional[MatchResult]:
        # 文件名去掉扩展名 → 尝试匹配参数名
        stem = fname.replace(".npy", "").replace(".npz", "")
        candidates = [
            stem,
            stem + ".weight",
            stem + ".bias",
        ]

        for c in candidates:
            if c in params:
                return self._try_load(c, fname, full_path, params[c])

        return None

    def _match_fuzzy(self, fname: str, full_path: Path,
                     params: Dict[str, Tuple[int, ...]]) -> Optional[MatchResult]:
        stem_lower = fname.lower().replace(".npy", "").replace(".npz", "")
        arr = self._load_array(full_path)
        if arr is None:
            return None

        actual_shape = tuple(arr.shape)
        total_elems = arr.size

        # 策略1: 文件名包含参数名的某部分
        for param_name, expected_shape in params.items():
            param_lower = param_name.lower().replace(".", "_").replace(" ", "_")
            # 拆成单词匹配
            pwords = set(re.findall(r'\w+', param_lower))
            fwords = set(re.findall(r'\w+', stem_lower))

            overlap = pwords & fwords
            if not overlap:
                continue

            sname = "".join(sorted(set(stem_lower.replace("_", ""))))
            pname = "".join(sorted(set(param_lower.replace("_", ""))))

            if overlap or (sname and sname in pname):
                if tuple(arr.shape) == expected_shape:
                    # Also check predefined map
                    for key in self._NAME_MAP:
                        if key in stem_lower:
                            mapped = self._NAME_MAP[key]
                            if mapped.lower() in param_lower:
                                return self._try_load(
                                    param_name, fname, full_path, expected_shape,
                                )

        # 策略2: 形状匹配 (最后一个兜底)
        # 只在形状完全一致且只有一个候选时用
        shape_matches = [
            pn for pn, ps in params.items()
            if ps == actual_shape
        ]
        if len(shape_matches) == 1 and stem_lower not in {"test_weight", "test_"}:
            return self._try_load(
                shape_matches[0], fname, full_path, actual_shape,
            )

        # 策略3: 元素总数匹配 (宽松)
        size_matches = [
            pn for pn, ps in params.items()
            if (len(ps) > 0 and np.prod(ps) == total_elems)
        ]
        if len(size_matches) == 1:
            matched_name = size_matches[0]
            reshaped = arr.reshape(params[matched_name])
            return self._try_load_with_arr(
                matched_name, fname, reshaped, params[matched_name],
            )

        return None

    def _try_load(self, param_name: str, fname: str, full_path: Path,
                  expected_shape: Tuple[int, ...]) -> MatchResult:
        arr = self._load_array(full_path)
        if arr is None:
            return MatchResult(
                param_name=param_name, weight_file=fname,
                shape_expected=expected_shape, shape_actual=(0,),
                error="load failed",
            )
        return self._try_load_with_arr(param_name, fname, arr, expected_shape)

    def _try_load_with_arr(self, param_name: str, fname: str, arr: np.ndarray,
                            expected_shape: Tuple[int, ...]) -> MatchResult:
        if tuple(arr.shape) != tuple(expected_shape):
            return MatchResult(
                param_name=param_name, weight_file=fname,
                shape_expected=expected_shape,
                shape_actual=tuple(arr.shape),
                error=f"shape mismatch: {tuple(arr.shape)} ≠ {expected_shape}",
            )

        ok = self._set_param(param_name, arr, expected_shape)
        return MatchResult(
            param_name=param_name, weight_file=fname,
            shape_expected=expected_shape,
            shape_actual=tuple(arr.shape),
            loaded=ok,
            error="" if ok else "set_param failed",
        )

    # ══════ 加载 ══════

    def _load_array(self, path: Path) -> Optional[np.ndarray]:
        if path.is_dir():
            return self._load_sharded(path)
        if path.suffix == ".npy":
            return np.load(str(path), allow_pickle=True)
        if path.suffix == ".npz":
            data = np.load(str(path), allow_pickle=True)
            return data[list(data.keys())[0]] if data else None
        return None

    def _load_sharded(self, shard_dir: Path) -> Optional[np.ndarray]:
        meta_path = shard_dir / "metadata.json"
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            parts = []
            for i in range(meta["num_shards"]):
                p = shard_dir / f"part_{i:04d}.npy"
                if p.exists():
                    parts.append(np.load(str(p), allow_pickle=True))
            if not parts:
                return None
            flat = np.concatenate(parts)
            return flat[:meta["total_elements"]].reshape(meta["original_shape"])
        except Exception:
            return None

    def _set_param(self, param_name: str, arr: np.ndarray,
                   expected_shape: Tuple[int, ...]) -> bool:
        # PyTorch model
        try:
            import torch
            tensor = torch.from_numpy(arr.astype(np.float32))
            parts = param_name.split(".")
            target = self.model
            for part in parts[:-1]:
                target = getattr(target, part)
            setattr(target, parts[-1],
                    torch.nn.Parameter(tensor.clone()) if len(parts) == 1
                    and isinstance(target, torch.nn.Module) else tensor)
            return True
        except Exception:
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        # dict-based model (state_dict)
        try:
            state = self.model.state_dict()
            if param_name in state:
                state[param_name] = arr.astype(np.float32)
                return True
        except Exception:
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        # Plain dict model
        try:
            if hasattr(self.model, param_name):
                setattr(self.model, param_name, arr)
                return True
            if hasattr(self.model, "__setitem__"):
                self.model[param_name] = arr
                return True
        except Exception:
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        logger.debug("Cannot set %s", param_name)
        return False


# ═══ 演示 ═══

def demo_auto_loader():
    print("=" * 60)
    print("权重自动扫描加载器 — 不依赖HuggingFace/网络")
    print("=" * 60)

    # 创建一个简单的测试模型
    try:
        import torch
        import torch.nn as nn

        class DemoModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.W_QKV = nn.Linear(64, 64)
                self.W_I = nn.Linear(64, 64)
                self.out_proj = nn.Linear(64, 64)

        model = DemoModel()
    except ImportError:
        print("⚠️ torch 不可用, 使用 numpy 模拟")
        model = type("MockModel", (), {
            "named_parameters": lambda: iter([
                ("W_QKV.weight", type("P", (), {"shape": (64, 64)})()),
                ("W_QKV.bias", type("P", (), {"shape": (64,)})()),
                ("out_proj.weight", type("P", (), {"shape": (64, 64)})()),
            ])
        })()

    loader = WeightAutoLoader(model)

    # 创建测试权重文件
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    np.save(str(tmp / "W_QKV_weight.npy"), np.random.randn(64, 64).astype(np.float32))
    np.save(str(tmp / "W_QKV_bias.npy"), np.zeros(64, dtype=np.float32))
    np.save(str(tmp / "out_proj_weight.npy"), np.random.randn(64, 64).astype(np.float32))
    np.save(str(tmp / "unused_blob.npy"), np.random.randn(128, 128).astype(np.float32))

    # 扫描加载
    report = loader.scan_and_load(str(tmp))

    print(f"\n[扫描] {report.total_files} 文件 → {report.total_params} 参数")
    print(f"  已加载: {report.loaded_count}")
    print(f"  未匹配文件: {report.unmatched_files}")
    print(f"  未填充参数: {report.unmatched_params}")

    if report.matched:
        print("\n[匹配详情]")
        for m in report.matched[:10]:
            print(f"  ✅ {m.param_name:30s} ← {m.weight_file:25s} {m.shape_actual}")

    if report.shape_mismatch:
        print("\n[形状不匹配]")
        for m in report.shape_mismatch[:5]:
            print(f"  ❌ {m.param_name} ← {m.weight_file}: {m.error}")

    print(f"\n[总结] {report.summary()}")

    # 验证已加载
    if report.loaded_count > 0:
        try:
            state = model.state_dict()
            loaded_params = [m.param_name for m in report.matched if m.loaded]
            for pn in loaded_params:
                val = state.get(pn)
                if val is not None:
                    print(f"  ✅ {pn}: {list(val.shape)} 已加载")
        except Exception:
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    # Cleanup
    import shutil
    shutil.rmtree(str(tmp), ignore_errors=True)

    # 扫描真实权重目录
    print()
    print("=" * 60)
    print("扫描真实 data/weights/ 目录")
    print("=" * 60)

    real_loader = WeightAutoLoader(model)
    real_report = real_loader.scan_and_load("data/weights")

    print(f"\n  文件: {real_report.total_files}")
    print(f"  已匹配: {len(real_report.matched)}")
    print(f"  未匹配文件 (可手动指定): {real_report.unmatched_files[:8]}")
    print(f"  未填充参数 (没有对应权重文件): {real_report.unmatched_params[:8]}")

    if real_report.unmatched_files:
        print("\n  💡 手动加载: loader.load_single('参数名', '文件名')")
        print("     例: loader.load_single('W_QKV.weight', 'data/weights/cognitive_matrix.npy')")

    print("=" * 60)
    print("自动扫描 ✅  断网也能跑  |  文件名模糊匹配  |  形状自动验证")
    print("=" * 60)


__all__ = ["WeightAutoLoader", "MatchResult", "ScanReport", "demo_auto_loader"]

