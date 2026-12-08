"""多后端注意力管理器 — 从 ABot-World 提取并适配天道系统

提供统一的 attention 接口，自动选择最优后端：
  - flash_attn_3 (Hopper GPU only)
  - flash_attn_2 (通用 GPU)
  - sageattn (SageAttention)
  - sdpa (PyTorch 内置，始终可用)

CPU 模式下自动降级为 SDPA，保证可用性。

来源: ABot-World-main/wan/modules/attention.py (Apache 2.0)
适配: 移除 SLA Triton 依赖，简化接口，增加 CPU 安全模式
"""

import warnings
import torch


# ═══════════════════════════════════════════════
# 后端可用性检测
# ═══════════════════════════════════════════════

def _check_flash_attn_3():
    """检测 Flash Attention 3 (仅 Hopper/H100)"""
    try:
        import flash_attn_interface
        if not torch.cuda.is_available():
            return False
        device_name = torch.cuda.get_device_name(0).lower()
        return "h100" in device_name or "hopper" in device_name
    except (ModuleNotFoundError, ImportError):
        return False


def _check_flash_attn_2():
    """检测 Flash Attention 2"""
    try:
        import flash_attn
        return torch.cuda.is_available()
    except (ModuleNotFoundError, ImportError):
        return False


def _check_sage_attn():
    """检测 SageAttention"""
    try:
        from sageattention import sageattn
        return torch.cuda.is_available()
    except (ModuleNotFoundError, ImportError):
        return False


def _check_sage_attn_3_blackwell():
    """检测 SageAttention 3 Blackwell (FP4)"""
    try:
        from sageattn3 import sageattn3_blackwell
        return torch.cuda.is_available()
    except (ModuleNotFoundError, ImportError):
        return False


FLASH_ATTN_3_AVAILABLE = _check_flash_attn_3()
FLASH_ATTN_2_AVAILABLE = _check_flash_attn_2()
SAGE_ATTN_AVAILABLE = _check_sage_attn()
SAGE_ATTN_3_BLACKWELL_AVAILABLE = _check_sage_attn_3_blackwell()


# 优先级从高到低
ATTN_BACKEND_PRIORITY = [
    "sageattn3",
    "sageattn",
    "flash_attn_3",
    "flash_attn_2",
    "sdpa",
]


def _is_backend_available(backend: str) -> bool:
    availability = {
        "sageattn3": SAGE_ATTN_3_BLACKWELL_AVAILABLE,
        "sageattn": SAGE_ATTN_AVAILABLE,
        "flash_attn_3": FLASH_ATTN_3_AVAILABLE,
        "flash_attn_2": FLASH_ATTN_2_AVAILABLE,
        "sdpa": True,
    }
    return availability.get(backend, False)


def get_available_backends() -> list:
    """返回当前环境可用的所有 attention 后端"""
    return [b for b in ATTN_BACKEND_PRIORITY if _is_backend_available(b)]


def _resolve_default_attn_backend() -> str:
    """根据优先级选择第一个可用的后端"""
    for name in ATTN_BACKEND_PRIORITY:
        if _is_backend_available(name):
            return name
    return "sdpa"


DEFAULT_ATTN_BACKEND = _resolve_default_attn_backend()


def get_default_backend() -> str:
    """获取当前默认的 attention 后端"""
    return DEFAULT_ATTN_BACKEND


# ═══════════════════════════════════════════════
# 后端能力检测
# ═══════════════════════════════════════════════

def _is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _can_use_backend(
    backend: str,
    q: torch.Tensor,
    q_lens=None,
    k_lens=None,
    dropout_p: float = 0.0,
    causal: bool = False,
    window_size=(-1, -1),
) -> bool:
    """检查指定后端是否支持当前输入参数"""
    b, _, _, d = q.shape
    has_varlen = q_lens is not None or k_lens is not None
    has_window = window_size != (-1, -1)
    has_dropout = dropout_p > 0

    if backend == "sageattn" or backend == "sageattn3":
        return not has_varlen and not has_window and not has_dropout
    if backend == "flash_attn_3":
        return not has_window and not has_dropout
    if backend == "flash_attn_2":
        return True
    if backend == "sdpa":
        return True
    return False


def _resolve_auto_backend(
    q: torch.Tensor,
    q_lens=None,
    k_lens=None,
    dropout_p: float = 0.0,
    causal: bool = False,
    window_size=(-1, -1),
) -> str:
    """自动选择支持当前参数的最优后端"""
    candidates = [DEFAULT_ATTN_BACKEND] + [
        b for b in ATTN_BACKEND_PRIORITY if b != DEFAULT_ATTN_BACKEND
    ]
    for backend in candidates:
        if not _is_backend_available(backend):
            continue
        if _can_use_backend(
            backend=backend,
            q=q,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            causal=causal,
            window_size=window_size,
        ):
            return backend
    return "sdpa"


# ═══════════════════════════════════════════════
# 各后端实现
# ═══════════════════════════════════════════════

def _flash_attention(
    q, k, v,
    q_lens=None, k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """Flash Attention 实现 (v2/v3)"""
    import flash_attn

    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == "cuda" and q.size(-1) <= 256

    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor([lq] * b, dtype=torch.int32).to(
            device=q.device, non_blocking=True
        )
    else:
        q = half(torch.cat([_u[:_v] for _u, _v in zip(q, q_lens)]))

    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor([lk] * b, dtype=torch.int32).to(
            device=k.device, non_blocking=True
        )
    else:
        k = half(torch.cat([_u[:_v] for _u, _v in zip(k, k_lens)]))
        v = half(torch.cat([_u[:_v] for _u, _v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_scale is not None:
        q = q * q_scale

    use_v3 = (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE
    if use_v3:
        import flash_attn_interface
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q, k=k, v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32
            ).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32
            ).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic,
        )[0].unflatten(0, (b, lq))
    else:
        x = flash_attn.flash_attn_varlen_func(
            q=q, k=k, v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32
            ).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32
            ).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
        ).unflatten(0, (b, lq))

    return x.type(out_dtype)


def _sage_attention(
    q, k, v,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    dtype=torch.bfloat16,
    smooth_k=True,
):
    """SageAttention 实现"""
    from sageattention import sageattn

    if q_scale is not None:
        q = q * q_scale

    half_dtypes = (torch.float16, torch.bfloat16)
    out_dtype = q.dtype
    if q.dtype not in half_dtypes:
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)

    kwargs = dict(tensor_layout="NHD", is_causal=causal, smooth_k=smooth_k)
    if softmax_scale is not None:
        kwargs["sm_scale"] = softmax_scale
    attn_output = sageattn(q, k, v, **kwargs)
    return attn_output.type(out_dtype)


def _sage_attention3_blackwell(
    q, k, v,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    dtype=torch.bfloat16,
):
    """SageAttention 3 Blackwell (FP4) 实现"""
    from sageattn3 import sageattn3_blackwell

    if q_scale is not None:
        q = q * q_scale

    half_dtypes = (torch.float16, torch.bfloat16)
    out_dtype = q.dtype
    if q.dtype not in half_dtypes:
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    attn_output = sageattn3_blackwell(q, k, v, is_causal=causal)
    return attn_output.transpose(1, 2).contiguous().type(out_dtype)


def _sdpa_attention(
    q, k, v,
    q_lens=None, k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    dtype=torch.bfloat16,
):
    """PyTorch SDPA 实现（CPU/GPU 通用）"""
    if q_lens is not None or k_lens is not None:
        warnings.warn(
            "Padding mask is disabled when using scaled_dot_product_attention. "
            "It can have a significant impact on performance."
        )

    q = q.transpose(1, 2).to(dtype if q.is_cuda else q.dtype)
    k = k.transpose(1, 2).to(dtype if k.is_cuda else k.dtype)
    v = v.transpose(1, 2).to(dtype if v.is_cuda else v.dtype)

    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        is_causal=causal,
        dropout_p=dropout_p,
        scale=softmax_scale,
    )

    out = out.transpose(1, 2).contiguous()
    return out


# ═══════════════════════════════════════════════
# 统一接口
# ═══════════════════════════════════════════════

def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens=None,
    k_lens=None,
    dropout_p: float = 0.0,
    softmax_scale: float = None,
    q_scale: float = None,
    causal: bool = False,
    window_size=(-1, -1),
    deterministic: bool = False,
    dtype=torch.bfloat16,
    fa_version=None,
    backend: str = "auto",
    smooth_k: bool = True,
) -> torch.Tensor:
    """统一注意力接口

    Args:
        q: 查询张量 [B, Lq, H, D]
        k: 键张量 [B, Lk, Hk, D]
        v: 值张量 [B, Lk, Hk, Dv]
        q_lens: 查询序列长度 [B]（变长序列）
        k_lens: 键序列长度 [B]（变长序列）
        dropout_p: dropout 概率
        softmax_scale: softmax 缩放因子
        q_scale: 查询缩放因子
        causal: 是否使用因果掩码
        window_size: 滑动窗口注意力大小
        deterministic: 是否使用确定性算法
        dtype: 计算数据类型
        fa_version: Flash Attention 版本 (2 or 3)
        backend: 后端选择 ('auto' | 'flash_attn_3' | 'flash_attn_2' | 'sageattn' | 'sageattn3' | 'sdpa')
        smooth_k: SageAttention 的 smooth-k 技术

    Returns:
        注意力输出 [B, Lq, H, Dv]
    """
    if backend == "auto":
        backend = _resolve_auto_backend(
            q=q,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            causal=causal,
            window_size=window_size,
        )

    if backend == "sageattn":
        return _sage_attention(
            q=q, k=k, v=v,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
            smooth_k=smooth_k,
        )
    elif backend == "sageattn3":
        return _sage_attention3_blackwell(
            q=q, k=k, v=v,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
        )
    elif backend in ("flash_attn_2", "flash_attn_3"):
        return _flash_attention(
            q=q, k=k, v=v,
            q_lens=q_lens, k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            dtype=dtype,
            version=2 if backend == "flash_attn_2" else 3,
        )
    else:
        return _sdpa_attention(
            q=q, k=k, v=v,
            q_lens=q_lens, k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            dtype=dtype,
        )
