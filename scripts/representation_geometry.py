# -*- coding: utf-8 -*-
"""表示几何诊断纯函数库（P297 验证阶段可复用工具）。

论文口径（勿改公式）：
  - von Neumann 谱熵：对表示矩阵 Z（行=序列点），Gram K=ZZ^T，
    λ_i=eigvalsh(K)（非负），p_i=λ_i/tr(K)，E=-Σ p_i·log p_i（0·log0=0）。
  - 平均转向角（mean turning angle）：v_k=z_{k+1}-z_k，
    C=(1/(L-2))·Σ_{k=1}^{L-2} arccos(clip(v_{k+1}·v_k/(‖v_{k+1}‖‖v_k‖),-1,1))。
    零差分向量跳过（避免 NaN）。

本模块约束（P145/P363）：
  - 纯 torch/math/typing 计算，无项目耦合，无装配逻辑，无训练器/优化器/backward。
  - 所有函数接受 torch.Tensor，返回 float / tuple / dict；不依赖任何 src/ 内部模块。
  - 数值稳健：负特征值截断到 0；cos 裁剪 [-1,1]；零差分向量跳过；tr(K)=0 时熵=0。

两种口径（由 runner 按表示形状分派，本库提供单矩阵函数 + 批量包装）：
  - 严格口径 [B,T,d]（token 序列）：逐 b 的 T×d 切片算 token 间 Gram 谱熵 + 相邻 token 差分转向角。
  - 适配口径 [B,d]（单向量批）：批内 B 个样本作"路径点"，Gram [B,B] + 相邻样本差分转向角（B≥3 才算曲率）。
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# 单矩阵纯函数
# ---------------------------------------------------------------------------
def spectral_entropy(Z: torch.Tensor, eps: float = 1e-12) -> float:
    """von Neumann 谱熵（对 2D 表示矩阵 Z，行=序列点）。

    Args:
        Z: [N, d] 表示矩阵（CPU 任意浮点 dtype）。
        eps: tr(K) 下限保护，防止除零。

    Returns:
        谱熵 E ∈ [0, log N]（nats）。秩退化/零矩阵返回 0.0。
    """
    if Z.dim() != 2:
        raise ValueError(f"spectral_entropy 要求 2D 矩阵，收到 shape={tuple(Z.shape)}")
    Z = Z.detach().to(torch.float64)
    # Gram K = Z Z^T（PSD；eigvalsh 对对称矩阵出实特征值）
    K = Z @ Z.t()
    # eigvalsh 返回升序；数值噪声可能出微小负值，截断到 0
    ev = torch.linalg.eigvalsh(K)
    ev = torch.clamp(ev, min=0.0)
    tr = float(ev.sum().item())
    if tr < eps:
        return 0.0
    p = ev / tr
    # 0·log0 = 0：只对 p>0 项求和
    pos = p > eps
    if not bool(pos.any()):
        return 0.0
    pp = p[pos]
    ent = float((-(pp * torch.log(pp))).sum().item())
    return ent


def mean_turning_angle(Z: torch.Tensor) -> Tuple[float, float]:
    """平均转向角（对 2D 表示矩阵 Z 的相邻行路径）。

    Args:
        Z: [L, d] 路径点序列（L 行）。

    Returns:
        (mean_angle, std_angle)：弧度制（0~π）。
        - L < 3 时无法形成转向角对，返回 (nan, nan)。
        - 所有相邻差分向量都零向量时返回 (nan, nan)。
    """
    if Z.dim() != 2:
        raise ValueError(f"mean_turning_angle 要求 2D 矩阵，收到 shape={tuple(Z.shape)}")
    L = Z.shape[0]
    if L < 3:
        return float("nan"), float("nan")
    Z = Z.detach().to(torch.float64)
    # v_k = z_{k+1} - z_k，shape [L-1, d]
    v = Z[1:] - Z[:-1]
    # 相邻差分对：v[k+1] 与 v[k]，共 L-2 对
    cos_list = []
    for k in range(v.shape[0] - 1):
        a = v[k]
        b = v[k + 1]
        na = float(a.norm().item())
        nb = float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            continue  # 零差分向量跳过，避免 NaN
        cos = float((a @ b).item()) / (na * nb)
        cos = max(-1.0, min(1.0, cos))  # 裁剪防 arccos 数值越界
        cos_list.append(math.acos(cos))
    if not cos_list:
        return float("nan"), float("nan")
    arr = torch.tensor(cos_list, dtype=torch.float64)
    mean = float(arr.mean().item())
    std = float(arr.std().item()) if arr.numel() > 1 else 0.0
    return mean, std


# ---------------------------------------------------------------------------
# 批量/口径包装
# ---------------------------------------------------------------------------
def sequence_metrics(Z: torch.Tensor) -> Dict[str, object]:
    """严格口径：对 [B, T, d] token 序列逐 b 算谱熵+曲率，跨 B 聚合均值/std。

    Args:
        Z: [B, T, d] 表示张量。

    Returns:
        dict:
          - per_seq_entropy: [B] 每序列熵
          - per_seq_curvature: [B] 每序列曲率均值
          - entropy_mean / entropy_std: 跨 B 聚合
          - curvature_mean / curvature_std: 跨 B 聚合
          - mode: "strict_3d"
    """
    if Z.dim() != 3:
        raise ValueError(f"sequence_metrics 要求 3D [B,T,d]，收到 shape={tuple(Z.shape)}")
    B, T, _d = Z.shape
    ents = []
    curs = []
    for b in range(B):
        Zb = Z[b]  # [T, d]
        ents.append(spectral_entropy(Zb))
        c_mean, _ = mean_turning_angle(Zb)
        curs.append(c_mean)
    ent_t = torch.tensor(ents, dtype=torch.float64)
    # 曲率可能含 nan（T<3 或全零差分），用 nanmean/nanstd
    cur_t = torch.tensor(curs, dtype=torch.float64)
    cur_valid = ~torch.isnan(cur_t)
    n_valid = int(cur_valid.sum().item())
    cur_vals = cur_t[cur_valid] if n_valid > 0 else torch.tensor([], dtype=torch.float64)
    out: Dict[str, object] = {
        "mode": "strict_3d",
        "batch_size": B,
        "seq_len": T,
        "dim": int(Z.shape[-1]),
        "per_seq_entropy": ent_t.tolist(),
        "per_seq_curvature": cur_t.tolist(),
        "entropy_mean": float(ent_t.mean().item()),
        "entropy_std": float(ent_t.std().item()) if B > 1 else 0.0,
        "curvature_mean": float(cur_vals.mean().item()) if n_valid > 0 else float("nan"),
        "curvature_std": float(cur_vals.std().item()) if n_valid > 1 else 0.0,
    }
    return out


def batch_adaptive_metrics(Z: torch.Tensor) -> Dict[str, object]:
    """适配口径：对 [B, d] 单向量批，批内 B 个样本作"路径点"算谱熵+曲率。

    注意：这是"批内样本路径"，非"时序路径"。曲率仅在 B≥3 时有意义，否则标 NaN。

    Args:
        Z: [B, d] 表示张量。

    Returns:
        dict: 同 sequence_metrics 结构，mode="adaptive_2d"。
    """
    if Z.dim() != 2:
        raise ValueError(f"batch_adaptive_metrics 要求 2D [B,d]，收到 shape={tuple(Z.shape)}")
    B, d = Z.shape
    ent = spectral_entropy(Z)
    c_mean, c_std = mean_turning_angle(Z)
    out: Dict[str, object] = {
        "mode": "adaptive_2d",
        "batch_size": B,
        "seq_len": None,  # 非时序
        "dim": int(d),
        "per_seq_entropy": [ent],
        "per_seq_curvature": [c_mean],
        "entropy_mean": ent,
        "entropy_std": 0.0,
        "curvature_mean": c_mean,
        "curvature_std": c_std,
        "note": "批内样本路径（非时序路径）；B<3 曲率为 NaN",
    }
    return out


def dispatch_metrics(Z: torch.Tensor, strict_3d: bool = True) -> Dict[str, object]:
    """按形状分派严格/适配口径。

    Args:
        Z: 表示张量。ndim==3 且 dim2>1 → 严格；否则适配。
        strict_3d: 配置开关；False 时即使 3D 也按每 b 切片后取适配口径（退化路径，一般不用）。

    Returns:
        dict: 来自 sequence_metrics 或 batch_adaptive_metrics。
    """
    if Z.dim() == 3 and strict_3d and Z.shape[1] > 1:
        return sequence_metrics(Z)
    if Z.dim() == 3:
        # 3D 但 T==1 或关闭 strict：压成 [B, d] 走适配
        return batch_adaptive_metrics(Z.reshape(Z.shape[0], -1))
    return batch_adaptive_metrics(Z)


# ---------------------------------------------------------------------------
# 自测（__main__ 直接跑，断言数值性质）
# ---------------------------------------------------------------------------
def _self_test() -> None:
    """数值性质自测：直线→曲率≈0；秩1→熵≈0；随机正交基→熵≈log N。"""
    torch.manual_seed(42)
    # 1) 直线路径：z_k = k * e1（一维沿 x 轴线性增长），转向角应≈0
    L = 20
    straight = torch.zeros(L, 4)
    for k in range(L):
        straight[k, 0] = float(k)
    c_mean, c_std = mean_turning_angle(straight)
    assert not math.isnan(c_mean), "直线路径曲率不应为 NaN"
    assert c_mean < 1e-6, f"直线路径曲率应≈0，实际={c_mean}"
    print(f"[PASS] 直线路径曲率={c_mean:.2e} (<1e-6)")

    # 2) 秩1矩阵：Z = u v^T（单方向），Gram 秩1 → 熵≈0
    u = torch.randn(8, 1)
    v = torch.randn(1, 16)
    rank1 = u @ v
    e_rank1 = spectral_entropy(rank1)
    assert e_rank1 < 0.1, f"秩1矩阵熵应≈0，实际={e_rank1}"
    print(f"[PASS] 秩1矩阵熵={e_rank1:.4f} (<0.1)")

    # 3) 随机正交基（Gram≈I/缩放）：谱熵≈log N（高熵）
    N = 16
    Q, _ = torch.linalg.qr(torch.randn(N, N))  # Q 正交，Q Q^T = I
    e_rand = spectral_entropy(Q)
    expected = math.log(N)
    assert abs(e_rand - expected) < 0.1, f"正交基熵应≈log({N})={expected:.4f}，实际={e_rand:.4f}"
    print(f"[PASS] 正交基熵={e_rand:.4f} ≈ log({N})={expected:.4f}")

    # 4) sequence_metrics 严格口径冒烟
    Z3 = torch.randn(8, 32, 64)
    m3 = sequence_metrics(Z3)
    assert m3["mode"] == "strict_3d"
    assert 0.0 <= m3["entropy_mean"] <= math.log(32) + 0.1
    print(f"[PASS] sequence_metrics strict_3d 熵均值={m3['entropy_mean']:.4f}, 曲率均值={m3['curvature_mean']:.4f}")

    # 5) 适配口径 B<3 曲率为 NaN
    Z2_small = torch.randn(2, 16)
    m2 = batch_adaptive_metrics(Z2_small)
    assert math.isnan(m2["curvature_mean"]), "B=2 适配口径曲率应为 NaN"
    print(f"[PASS] B=2 适配口径曲率=NaN（符合预期）")

    print("[ALL PASS] representation_geometry 自测全部通过")


if __name__ == "__main__":
    _self_test()
