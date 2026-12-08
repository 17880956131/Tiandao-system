# -*- coding: utf-8 -*-
"""
TensorShard — 张量字典分片落盘 / 回载（单文件硬线 ≤ max_mb）

[P290] 背景：25 组件状态打包成单个 .pt 会产出 GB 级文件（云盘 2GB 单文件
上限无法上传，且违背工程既有的"单文件 ≤500MB"硬约束）。本模块把
「键 → 张量 / int8 量化条目 {q,scale,dtype,shape}」的字典落盘为：

  - 单文件 <prefix>.pt              总量 ≤ 阈值：保持紧凑（兼容旧格式）
  - 分片   <prefix>__part{NNN}.pt   超阈值：按 dim0 二级切分后装箱，单片 ≤ 阈值

加载端按记录回载并沿 dim0 拼接，语义与单文件完全等价（int8 条目拼 q 张量，
scale/dtype 取首片）。

设计原则：
  - 阈值由调用方传入（配置驱动），本模块不含业务硬编码数值
  - 落盘后 getsize 复核（L2 尺寸闸门）：单文件实测超限则删除并转二级切分
  - L8 降级：单键异常不阻断其余键
"""
from __future__ import annotations

import io
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

__all__ = ["bytes_of", "safe_name", "save_tensor_dict", "load_tensor_dict",
           "save_object", "load_object", "dir_max_file_mb"]


def bytes_of(v: Any) -> int:
    """张量（或 int8 量化条目）占用的字节数；其它类型计 0。"""
    if isinstance(v, torch.Tensor):
        return int(v.numel() * v.element_size())
    if isinstance(v, dict) and isinstance(v.get("q"), torch.Tensor):
        q = v["q"]
        return int(q.numel() * q.element_size())
    return 0


def safe_name(name: Any) -> str:
    """组件名 → 文件名安全串（保留字母数字与 . _ -）。"""
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(name))


def _iter_chunks(v: Any, budget_bytes: int) -> Iterator[Tuple[Any, int]]:
    """按预算产出 (chunk, nbytes)：单值超预算时沿 dim0 等分切块。"""
    nb = bytes_of(v)
    if nb <= budget_bytes:
        yield v, nb
        return
    t = v.get("q") if isinstance(v, dict) else v
    if not isinstance(t, torch.Tensor) or t.dim() == 0 or t.shape[0] < 2:
        yield v, nb
        return
    row_elems = max(1, t.numel() // max(1, int(t.shape[0])))
    per = max(1, budget_bytes // max(1, t.element_size() * row_elems))
    n = max(2, -(-int(t.shape[0]) // per))
    span = max(1, -(-int(t.shape[0]) // n))
    for s in range(0, int(t.shape[0]), span):
        e = min(s + span, int(t.shape[0]))
        # detach().clone()：切片是原张量 storage 的视图，直接 torch.save 会把
        # 整块 storage 一并序列化（分片失效），必须复制成独立 storage。
        seg = t[s:e].detach().clone()
        if isinstance(v, dict):
            piece = dict(v)
            piece["q"] = seg
        else:
            piece = seg
        yield piece, bytes_of(piece)


def save_tensor_dict(td: Dict[str, Any], out_dir: str, prefix: str,
                     max_mb: float) -> Dict[str, Any]:
    """把 key→张量/量化条目 的字典落盘（单文件或分片）。

    返回 {"single", "parts", "files", "max_size_mb", "n_parts", "ok"}：
      - single 非空 → 单文件落盘，parts 为 None
      - 否则 parts 为分片文件列表（沿 dim0 拼接可无损回载）
      - ok = 全部落盘文件实测尺寸 ≤ max_mb（L2 尺寸闸门结论）
    """
    os.makedirs(out_dir, exist_ok=True)
    budget = max(1024, int(float(max_mb) * 1024 * 1024))  # 阈值即硬线（≥1KB 防退化）
    total = sum(bytes_of(v) for v in td.values())
    if total <= budget:
        fname = f"{prefix}.pt"
        path = os.path.join(out_dir, fname)
        torch.save(td, path)
        size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
        if size_mb <= float(max_mb):
            return {"single": fname, "parts": None, "files": [fname],
                    "max_size_mb": round(size_mb, 3), "n_parts": 1, "ok": True}
        os.remove(path)  # 闸门拦截：实测超限 → 强制二级切分

    parts: List[Dict[str, List[Any]]] = []
    cur: Dict[str, List[Any]] = {}
    cur_bytes = 0
    for k, v in td.items():
        for piece, nb in _iter_chunks(v, budget):
            if cur and cur_bytes + nb > budget:
                parts.append(cur)
                cur, cur_bytes = {}, 0
            cur.setdefault(k, []).append(piece)
            cur_bytes += nb
    if cur:
        parts.append(cur)

    files: List[str] = []
    max_size = 0.0
    for i, p in enumerate(parts):
        fname = f"{prefix}__part{i:03d}.pt"
        path = os.path.join(out_dir, fname)
        torch.save(p, path)
        max_size = max(max_size, os.path.getsize(path) / (1024.0 * 1024.0))
        files.append(fname)
    return {"single": None, "parts": files, "files": files,
            "max_size_mb": round(max_size, 3), "n_parts": len(parts),
            "ok": bool(max_size <= float(max_mb))}


def load_tensor_dict(out_dir: str, info: Dict[str, Any]) -> Dict[str, Any]:
    """从单文件或分片重建 key→值 字典（与 save_tensor_dict 对称）。"""
    single = info.get("single")
    if single:
        return torch.load(os.path.join(out_dir, single), map_location="cpu",
                          weights_only=False)
    acc: Dict[str, List[Any]] = {}
    for fname in info.get("parts", []) or []:
        part = torch.load(os.path.join(out_dir, fname), map_location="cpu",
                          weights_only=False)
        for k, chunks in part.items():
            acc.setdefault(k, []).extend(chunks)
    out: Dict[str, Any] = {}
    for k, chunks in acc.items():
        head = chunks[0]
        if isinstance(head, dict) and "q" in head:
            q = (torch.cat([c["q"] for c in chunks], dim=0)
                 if len(chunks) > 1 else head["q"])
            out[k] = {"q": q, "scale": head["scale"], "dtype": head["dtype"],
                      "shape": tuple(q.shape)}
        elif len(chunks) > 1:
            out[k] = torch.cat(chunks, dim=0)
        else:
            out[k] = head
    return out


def save_object(obj: Any, out_dir: str, prefix: str,
                max_mb: float) -> Dict[str, Any]:
    """任意可 pickle 对象（如 optimizer.state_dict 嵌套结构）分片落盘。

    嵌套结构无法按键做张量级切分，故采用字节级二级切分：序列化后按预算
    切块，每块 ≤ max_mb。返回信息与 save_tensor_dict 同构（byte_split 标记
    区分字节分片，供 load_object 对称回载）。
    """
    os.makedirs(out_dir, exist_ok=True)
    budget = max(1024, int(float(max_mb) * 1024 * 1024))  # 阈值即硬线（≥1KB 防退化）
    buf = io.BytesIO()
    torch.save(obj, buf)
    data = buf.getvalue()
    if len(data) <= budget:
        fname = f"{prefix}.pt"
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(data)
        return {"single": fname, "parts": None, "files": [fname],
                "max_size_mb": round(len(data) / (1024.0 * 1024.0), 3),
                "n_parts": 1, "ok": True, "byte_split": False}
    parts: List[str] = []
    max_size = 0.0
    for i, s in enumerate(range(0, len(data), budget)):
        chunk = data[s:s + budget]
        fname = f"{prefix}__part{i:03d}.bin"
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(chunk)
        max_size = max(max_size, len(chunk) / (1024.0 * 1024.0))
        parts.append(fname)
    return {"single": None, "parts": parts, "files": parts,
            "max_size_mb": round(max_size, 3), "n_parts": len(parts),
            "ok": bool(max_size <= float(max_mb)), "byte_split": True}


def load_object(out_dir: str, info: Dict[str, Any]) -> Any:
    """从单文件或字节分片回载任意对象（与 save_object 对称）。"""
    single = info.get("single")
    if single:
        return torch.load(os.path.join(out_dir, single), map_location="cpu",
                          weights_only=False)
    buf = io.BytesIO()
    for fname in info.get("parts", []) or []:
        with open(os.path.join(out_dir, fname), "rb") as f:
            buf.write(f.read())
    buf.seek(0)
    return torch.load(buf, map_location="cpu", weights_only=False)


def dir_max_file_mb(out_dir: str, names: Optional[List[str]] = None) -> float:
    """目录内落盘文件的最大实测尺寸（MB）——L2 闸门复核用。"""
    mx = 0.0
    if names is None:
        names = [n for n in os.listdir(out_dir)
                 if os.path.isfile(os.path.join(out_dir, n))]
    for n in names:
        p = os.path.join(out_dir, n)
        if os.path.isfile(p):
            mx = max(mx, os.path.getsize(p) / (1024.0 * 1024.0))
    return round(mx, 3)
