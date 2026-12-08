# -*- coding: utf-8 -*-
"""权重镜像量化导出（SwarmMirror）— 虫族协议权重镜像的"超压缩"层（P113 接入）

用户诉求（2026-08-18，"虫族心跳…涉及超压缩量化权重的世代分布"）：
  候选晋升节点需持"重建主体的最小完备集"（完整镜像=代码+权重+记忆）。
  本模块 = 权重镜像的超压缩量化 + 世代分布管理——把 checkpoint 压缩为小体积
  量化镜像（int8/4bit），按世代登记分发到候选节点（镜像完整度参与晋升仲裁打分）。

设计（复用不重造，语义区分）：
  - IterativeCompressionPipeline（P88）= 训练时压缩回注（需 e2e 装配，训练闭环）
  - SwarmMirror（本模块）= 镜像分布转换（纯 checkpoint 级，无模型依赖，只读导出）
  - 对称量化：scale = max|t|/(2^(bits-1)-1)；q = round(t/scale)；解量化重建

硬约束：默认关零回归 / 配置驱动 / L8 失败跳过 / 世代保留（镜像按代命名，不覆盖）/
        量化误差登记（L10 诚实：压缩有损，解量化重建误差如实记录）
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("SwarmMirror")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("swarm_mirror 执行失败: %s", e)
    yaml = None


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _load_config() -> Dict[str, Any]:
    try:
        path = ""
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            path = _get_cfg("swarm_runtime", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            path = os.path.join(root, "configs", "swarm_runtime.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("swarm_runtime", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("镜像量化配置加载失败(用缺省): %s", e)
    return {}

def _quantize_sym(t, bits: int):
    """对称量化：返回 (q, scale)。t 为 CPU float32/float64 张量。"""
    import torch
    qmax = float(2 ** (bits - 1) - 1)
    scale = float(t.abs().max()) / qmax if t.numel() else 0.0
    if scale <= 0:
        return torch.zeros_like(t, dtype=torch.int8), 0.0
    q = torch.round(t / scale).clamp(-qmax, qmax)
    return q.to(torch.int8), scale


def _pack4(q16: "torch.Tensor") -> "torch.Tensor":
    """两个 4bit（-8..7）连续元素打包进一个 int8（真实减半体积）。"""
    import torch
    flat = (q16.reshape(-1).to(torch.uint8)) & 0x0F
    n = flat.numel()
    if n % 2:
        flat = torch.cat([flat, torch.zeros(1, dtype=torch.uint8)])
    pairs = flat[: 2 * (n // 2)].view(-1, 2)
    return (pairs[:, 0] | (pairs[:, 1] << 4)).to(torch.int8)


def _unpack4(packed: "torch.Tensor") -> "torch.Tensor":
    import torch
    p = packed.to(torch.uint8)
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    v = torch.stack([lo, hi], dim=-1).reshape(-1)  # uint8 0..15，长度 = 2×packed
    # 4bit 二进制补码符号扩展：8..15 → 减 16 还原负值（-7..7）
    return torch.where(v > 7, v - 16, v).to(torch.int8)


class SwarmMirror:
    """权重镜像超压缩量化 + 世代分布（只读导出，默认关）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", False))
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        rel = cfg.get("mirror_dir", "data/swarm/mirror")
        self.mirror_dir = rel if os.path.isabs(rel) else os.path.join(root, rel)
        self.default_bits = int(cfg.get("default_bits", 8))
        self._stats = {"exports": 0, "loads": 0}

    def _manifest_path(self) -> str:
        return os.path.join(self.mirror_dir, "manifest.json")

    def _load_manifest(self) -> Dict[str, Any]:
        try:
            if os.path.exists(self._manifest_path()):
                with open(self._manifest_path(), "r", encoding="utf-8") as f:
                    return json.load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("镜像清单读取失败(视为空): %s", str(e)[:80])
        return {}

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        try:
            os.makedirs(self.mirror_dir, exist_ok=True)
            with open(self._manifest_path(), "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("镜像清单落盘失败(继续): %s", str(e)[:80])

    # ── 导出 ──

    def export_mirror(self, checkpoint_path: str, gen: Any = None,
                      bits: Optional[int] = None) -> Dict[str, Any]:
        """把 checkpoint 超压缩为量化镜像，按世代登记。

        Args:
            checkpoint_path: 源 checkpoint（state_dict 或 {key: tensor}）
            gen: 世代号（缺省取文件名或时间戳）
            bits: 量化位数（8/4，缺省配置）
        Returns:
            {ok, gen, bits, mirror_file, src_size, mirror_size, ratio, max_rel_err}
        """
        if not self.ok:
            return {"ok": False, "error": "swarm_mirror disabled"}
        import torch
        try:
            if not os.path.exists(checkpoint_path):
                return {"ok": False, "error": f"checkpoint 不存在: {checkpoint_path}"}
            sd = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(sd, dict) and any(isinstance(v, dict) for v in sd.values()):
                flat = {}
                for k, v in sd.items():
                    if isinstance(v, dict):
                        for k2, t in v.items():
                            flat[f"{k}.{k2}"] = t
                    else:
                        flat[k] = v
                sd = flat
            tensors = {k: v.detach().cpu() for k, v in sd.items()
                       if isinstance(v, torch.Tensor) and v.dtype.is_floating_point}
            if not tensors:
                return {"ok": False, "error": "checkpoint 无可量化浮点张量"}
            bits = int(bits or self.default_bits)
            if bits not in (8, 4):
                bits = 8

            q_state: Dict[str, Any] = {"_swarm_mirror": {"bits": bits, "exported": _ts()}}
            max_rel_err = 0.0
            for k, t in tensors.items():
                shape = list(t.shape)
                if bits == 8:
                    q, scale = _quantize_sym(t, 8)
                    q_state[k] = {"q": q, "scale": scale, "shape": shape}
                    est = _dequant(q, scale)
                else:
                    q16, scale = _quantize_sym(t, 4)
                    q_state[k] = {"q": _pack4(q16), "scale": scale, "shape": shape}
                    est = _dequant(_unpack4(_pack4(q16)), scale)
                    if est.numel() != t.numel():
                        est = est[: t.numel()]  # 奇数元素时解包多出的 pad 尾裁
                est = est.reshape(t.shape)  # 展平量化后还原原形状再算误差
                denom = float(t.abs().max()) if t.numel() else 0.0
                if denom > 1e-9:
                    max_rel_err = max(max_rel_err, float((est - t).abs().max() / denom))

            gen = gen or (os.path.splitext(os.path.basename(checkpoint_path))[0]
                          if gen is None else str(gen))
            if gen is None:
                gen = time.strftime("%Y%m%d_%H%M%S")
            os.makedirs(self.mirror_dir, exist_ok=True)
            mirror_file = os.path.join(self.mirror_dir, f"mirror_gen_{gen}_{bits}bit.pt")
            torch.save(q_state, mirror_file)

            src_size = os.path.getsize(checkpoint_path)
            mirror_size = os.path.getsize(mirror_file)
            manifest = self._load_manifest()
            manifest.setdefault("generations", {})[str(gen)] = {
                "mirror_file": os.path.basename(mirror_file),
                "bits": bits, "src_size": src_size,
                "mirror_size": mirror_size, "ratio": round(src_size / max(mirror_size, 1), 2),
                "max_rel_err": round(max_rel_err, 6), "created_at": _ts(),
            }
            self._save_manifest(manifest)
            self._stats["exports"] += 1
            logger.info("权重镜像导出 gen=%s bits=%d %d→%d bytes (ratio %.2f×)",
                        gen, bits, src_size, mirror_size, src_size / max(mirror_size, 1))
            return {"ok": True, "gen": str(gen), "bits": bits,
                    "mirror_file": mirror_file, "src_size": src_size,
                    "mirror_size": mirror_size,
                    "ratio": round(src_size / max(mirror_size, 1), 2),
                    "max_rel_err": round(max_rel_err, 6)}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("权重镜像导出失败: %s", str(e)[:120])
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── 解量化重建 ──

    def load_mirror(self, mirror_path: str) -> Dict[str, Any]:
        """解量化重建 checkpoint（候选节点晋升时用）。"""
        import torch
        if not self.ok or not os.path.exists(mirror_path):
            return {"ok": False, "error": "disabled 或镜像不存在"}
        try:
            q_state = torch.load(mirror_path, map_location="cpu")
            meta = q_state.get("_swarm_mirror", {})
            bits = int(meta.get("bits", 8))
            sd = {}
            for k, v in q_state.items():
                if k == "_swarm_mirror":
                    continue
                if not isinstance(v, dict) or "q" not in v:
                    continue
                q = v["q"]
                shape = list(v.get("shape") or [])
                if bits == 4:
                    q = _unpack4(q)
                    n = 1
                    for s in shape:
                        n *= s
                    if q.numel() > n:
                        q = q[:n]  # 奇数元素时截掉 pad
                t = _dequant(q, float(v.get("scale", 0.0)))
                if shape:
                    t = t.reshape(shape)
                sd[k] = t
            self._stats["loads"] += 1
            return {"ok": True, "bits": bits, "state_dict": sd}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def get_report(self) -> Dict[str, Any]:
        manifest = self._load_manifest()
        return {
            "module": "SwarmMirror (P113 权重镜像超压缩)",
            "ok": self.ok, "mirror_dir": self.mirror_dir,
            "stats": dict(self._stats),
            "generations": manifest.get("generations", {}),
        }


def _dequant(q, scale: float):
    return q.float() * scale


__all__ = ["SwarmMirror", "_quantize_sym", "_pack4", "_unpack4"]
