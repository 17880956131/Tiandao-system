# -*- coding: utf-8 -*-
"""refined 精炼产物统一消费助手（设计 §3.6，Phase C：只读盘点 + 样例可读校验）。

现状（2026-09-10 核对）：data/weights/refined/ 扁平 manifest 12 键与
weight_registry.yaml cross_refs.mappings 组件名**零精确命中**（covered=0）→
lm_head/embedding/cognitive_matrix 等键语义未登记，禁止盲接。
本模块先提供**只读**能力：清单/版本/按需还原数组/覆盖盘点，供审计与决策。
实际"manifest 键 → 当前组件参数键"映射在用户拍板口径（§六.2）后登记再接入加载。

说明：仅用 numpy/stdlib（数组还原），不 import torch。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

try:  # numpy 为工具层既有依赖（精炼产物本身是 numpy 压缩格式）
    import numpy as np  # noqa: F401
except Exception:  # noqa: BLE001
    np = None  # type: ignore


def _project_root() -> str:
    _p = os.path.abspath(__file__)
    # refined.py 位于 src/common/L2_0_tools/modeling/weights/pipeline/ →
    # 上溯 7 级（file+6 目录）到项目根
    for _ in range(7):
        _p = os.path.dirname(_p)
    return _p


def refined_manifest(project_root: str = "") -> Dict[str, Any]:
    """读取 refined/manifest.json（缺省 data/weights/refined/）。L8 空 dict。"""
    root = project_root or _project_root()
    try:
        with open(os.path.join(root, "data", "weights", "refined",
                               "manifest.json"), "r", encoding="utf-8") as f:
            import json
            data = json.load(f)
        return dict(data) if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def refined_version(project_root: str = "") -> Dict[str, Any]:
    """读取 refined/version.json。L8 空 dict。"""
    root = project_root or _project_root()
    try:
        with open(os.path.join(root, "data", "weights", "refined",
                               "version.json"), "r", encoding="utf-8") as f:
            import json
            data = json.load(f)
        return dict(data) if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def refined_keys(project_root: str = "") -> List[str]:
    """refined 产物键清单（manifest 顶层键）。"""
    m = refined_manifest(project_root)
    return [str(k) for k in m.keys()]


def _decompress_wnpz(data: bytes) -> bytes:
    """返回 wnpz 文件内的 gzip 数据流（以魔数 \x1f\x8b 定位）。"""
    idx = data.find(b"\x1f\x8b")
    if idx < 0:
        return b""
    return data[idx:]


def _read_wnpz(fpath: str, shape: Any, dtype: str) -> Any:
    """按 manifest 元数据（shape/dtype）+ gzip 流还原数组。

    说明：磁盘 wnpz 存在新旧两代布局（新=refinery/core SHAPE/TYPE 头；
    旧=无标签直排 shape 后接 gzip）。统一以 gzip 魔数定位数据流解码，
    shape/dtype 一律以 manifest 为权威 → 与写器版本解耦。
    """
    import gzip
    try:
        with open(fpath, "rb") as f:
            data = f.read()
        payload = _decompress_wnpz(data)
        if not payload:
            return None
        arr = np.frombuffer(gzip.decompress(payload), dtype=np.dtype(dtype))
        return arr.reshape(tuple(int(d) for d in shape))
    except Exception:  # noqa: BLE001 — 单文件损坏 → None（L8）
        return None


def load_refined_arrays(project_root: str = "",
                        names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """按 manifest 还原精炼权重数组（自读 data/weights/refined/*.wnpz）。

    说明：不复用 refinery/io.load_refined_weights——其"归一化加载"优先
    refined/core/{ver}/ 子目录并在存在但空 core 目录时提前返回 {}，读不到
    本扁平 refined 目录。本函数按同格式（io._decompress 一致）直接解析。

    Returns:
        {key: np.ndarray}；任一失败整体空 dict（L8，不抛）。样例只读校验用。
    """
    root = project_root or _project_root()
    if np is None:
        return {}
    man = refined_manifest(root)
    if not man:
        return {}
    weight_dir = os.path.join(root, "data", "weights", "refined")
    want = set(names) if names else set(man.keys())
    out: Dict[str, Any] = {}
    for key in sorted(man.keys()):
        if key not in want:
            continue
        entry = man[key]
        if not isinstance(entry, dict):
            continue
        fpath = os.path.join(weight_dir, str(entry.get("file", "")))
        if not os.path.exists(fpath):
            continue
        arr = _read_wnpz(fpath, entry.get("shape"), str(entry.get("dtype", "")))
        if arr is not None:
            out[key] = arr
    return out


def coverage_against(keys: Iterable[str],
                     known_names: Iterable[str]) -> Dict[str, Any]:
    """键覆盖盘点：输入键中多少能在已知组件/登记名中精确命中。

    Args:
        keys: 待盘点键（如 refined manifest 键）
        known_names: 已知组件/登记名（如 cross_refs.mappings 键）

    Returns:
        {"total": n, "covered": [已命中], "uncovered": [未命中]}
    """
    known = {str(n) for n in known_names}
    src = list({str(k) for k in keys})
    covered = [k for k in src if k in known]
    return {
        "total": len(src),
        "covered": covered,
        "uncovered": [k for k in src if k not in known],
    }
