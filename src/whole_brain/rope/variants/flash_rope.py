# -*- coding: utf-8 -*-
"""Flash RoPE — 从 ABot-World helios_kernels/triton_rope.py 提取

FlashRoPETransposed: Triton 加速的 Rotary Position Embedding 内核。
使用 interleaved cos/sin 布局，比标准 PyTorch RoPE 更高效。

输入: x [B, seq_len, n_heads, head_dim]
      freqs_cis [B, seq_len, head_dim*2]

注意: 需要 Triton 和 CUDA GPU。CPU 环境下自动回退为 None。

来源: ABot-World-main/wan/modules/helios_kernels/triton_rope.py (Apache 2.0)
"""
import torch

try:
    import triton
    import triton.language as tl
    from whole_brain._triton_utils import calculate_settings, torch_gpu_device
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if not _HAS_TRITON:
    FlashRoPETransposed = None  # type: ignore
else:

    @triton.jit
    def _apply_rope_transposed_kernel(
        X,
        Out,
        cos,
        sin,
        n_heads: tl.constexpr,
        stride_x: tl.constexpr,
        stride_out: tl.constexpr,
        stride_freq: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        freq_row_idx = row_idx // n_heads

        half_head_dim = head_dim // 2
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < half_head_dim

        x_ptr = X + row_idx * stride_x
        out_ptr = Out + row_idx * stride_out
        cos_ptr = cos + freq_row_idx * stride_freq
        sin_ptr = sin + freq_row_idx * stride_freq

        x_real = tl.load(x_ptr + col_offsets * 2, mask=mask, other=0.0)
        x_imag = tl.load(x_ptr + col_offsets * 2 + 1, mask=mask, other=0.0)
        cos_even = tl.load(cos_ptr + col_offsets * 2, mask=mask, other=0.0)
        sin_odd = tl.load(sin_ptr + col_offsets * 2 + 1, mask=mask, other=0.0)

        out_even = x_real * cos_even - x_imag * sin_odd
        out_odd = x_real * sin_odd + x_imag * cos_even

        tl.store(out_ptr + col_offsets * 2, out_even, mask=mask)
        tl.store(out_ptr + col_offsets * 2 + 1, out_odd, mask=mask)

    class FlashRoPETransposed(torch.autograd.Function):
        """Triton 加速的 RoPE (interleaved cos/sin 布局)

        Usage:
            freqs_cis = ...  # [B, seq, head_dim*2] cos at even, sin at odd
            out = FlashRoPETransposed.apply(x, freqs_cis)
        """

        @staticmethod
        def forward(ctx, x, freqs_cis):
            B, seq_len, n_heads, head_dim = x.shape

            x_flat = x.reshape(-1, head_dim).contiguous()
            device = x_flat.device
            out = torch.empty_like(x_flat)

            freqs_flat = freqs_cis.reshape(B * seq_len, -1).contiguous()
            half_dim = freqs_flat.shape[-1] // 2
            cos = freqs_flat[:, :half_dim].contiguous()
            sin = freqs_flat[:, half_dim:].contiguous()

            n_rows = x_flat.shape[0]
            BLOCK_SIZE, num_warps = calculate_settings(head_dim // 2)

            with torch_gpu_device(device):
                _apply_rope_transposed_kernel[(n_rows,)](
                    x_flat,
                    out,
                    cos,
                    sin,
                    n_heads,
                    x_flat.stride(0),
                    out.stride(0),
                    cos.stride(0),
                    head_dim,
                    BLOCK_SIZE=BLOCK_SIZE,
                    num_warps=num_warps,
                )

            out = out.reshape(B, seq_len, n_heads, head_dim)

            ctx.save_for_backward(cos, sin)
            ctx.n_heads = n_heads
            ctx.BLOCK_SIZE = BLOCK_SIZE
            ctx.num_warps = num_warps
            ctx.head_dim = head_dim

            return out

        @staticmethod
        def backward(ctx, grad_output):
            cos, sin = ctx.saved_tensors

            B, seq_len, n_heads, head_dim = grad_output.shape
            grad_flat = grad_output.reshape(-1, head_dim).contiguous()
            device = grad_flat.device
            grad_x = torch.empty_like(grad_flat)

            sin_neg = -sin  # RoPE 反向: sin 取负

            n_rows = grad_flat.shape[0]

            with torch_gpu_device(device):
                _apply_rope_transposed_kernel[(n_rows,)](
                    grad_flat,
                    grad_x,
                    cos,
                    sin_neg,
                    ctx.n_heads,
                    grad_flat.stride(0),
                    grad_x.stride(0),
                    cos.stride(0),
                    ctx.head_dim,
                    BLOCK_SIZE=ctx.BLOCK_SIZE,
                    num_warps=ctx.num_warps,
                )

            grad_x = grad_x.reshape(B, seq_len, n_heads, head_dim)
            return grad_x, None
