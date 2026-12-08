# -*- coding: utf-8 -*-
"""Flash Norm — 从 ABot-World helios_kernels/triton_norm.py 提取

Flash LayerNorm 和 Flash RMSNorm 的 Triton 内核实现。
比标准 PyTorch LayerNorm/RMSNorm 在内核融合上更高效。

- FlashLayernorm: 融合前向+反向 Triton 内核
- FlashRMSNorm: 融合前向+反向 Triton 内核 (支持 GEMMA 模式)

注意: 需要 Triton 和 CUDA GPU。CPU 环境下自动回退为 None。

来源: ABot-World-main/wan/modules/helios_kernels/triton_norm.py (Apache 2.0)
"""
import torch

try:
    import triton
    import triton.language as tl
    from whole_brain._triton_utils import calculate_settings, torch_gpu_device
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

# ═══════════════════════════════════════════════════════
# CPU 安全降级
# ═══════════════════════════════════════════════════════
if not _HAS_TRITON:
    FlashLayernorm = None  # type: ignore
    FlashRMSNorm = None  # type: ignore

    def flash_layernorm(module, X):
        """CPU 降级: 使用标准 LayerNorm"""
        return module(X)

    def flash_rms_norm(module, X, gemma=False):
        """CPU 降级: 使用标准 RMSNorm"""
        return module(X)

    def replace_all_norms_with_flash(model):
        """CPU 降级: 无操作"""
        return model
else:

    # ═══════════════════════════════════════════════════════
    # Triton LayerNorm Kernels
    # ═══════════════════════════════════════════════════════

    @triton.jit
    def _layernorm_forward_kernel(
        Y, Y_row_stride,
        X, X_row_stride,
        W, b, r, mu,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        Y += row_idx * Y_row_stride
        X += row_idx * X_row_stride
        r += row_idx
        mu += row_idx

        X_row = tl.load(X + col_offsets, mask=mask, other=0).to(tl.float32)
        W_row = tl.load(W + col_offsets, mask=mask, other=0).to(tl.float32)
        b_row = tl.load(b + col_offsets, mask=mask, other=0).to(tl.float32)

        mean_X = tl.sum(X_row, axis=0) / n_cols
        XX = tl.where(mask, X_row - mean_X, 0)
        row_var = tl.sum(XX * XX, axis=0) / n_cols
        inv_var = tl.math.rsqrt(row_var + eps)
        tl.store(r, inv_var)
        tl.store(mu, mean_X)
        output = (XX * inv_var) * W_row + b_row
        tl.store(Y + col_offsets, output, mask=mask)

    @triton.jit
    def _layernorm_backward_kernel(
        dY, dY_row_stride,
        X, X_row_stride,
        W, b, r, mu,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        dY += row_idx * dY_row_stride
        X += row_idx * X_row_stride
        r += row_idx
        mu += row_idx

        dY_row = tl.load(dY + col_offsets, mask=mask, other=0).to(tl.float32)
        X_row = tl.load(X + col_offsets, mask=mask, other=0).to(tl.float32)
        W_row = tl.load(W + col_offsets, mask=mask, other=0).to(tl.float32)

        inv_var = tl.load(r).to(tl.float32)
        mean = tl.load(mu).to(tl.float32)
        normed = (X_row - mean) * inv_var
        dY_W = dY_row * W_row
        dX_row = dY_W - tl.sum(dY_W, axis=0) / n_cols - normed * tl.sum(dY_W * normed, axis=0) / n_cols
        dX_row = dX_row * inv_var
        tl.store(dY + col_offsets, dX_row, mask=mask)

    class FlashLayernorm(torch.autograd.Function):
        """Flash LayerNorm — Triton 融合前向+反向"""

        @staticmethod
        def forward(ctx, X, W, b, eps):
            shape = X.shape
            dim = shape[-1]
            X = X.view(-1, dim)
            n_rows, n_cols = X.shape
            BLOCK_SIZE, num_warps = calculate_settings(n_cols)
            device = X.device
            Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=device)
            r = torch.empty(n_rows, dtype=torch.float32, device=device)
            mu = torch.empty(n_rows, dtype=torch.float32, device=device)

            with torch_gpu_device(device):
                _layernorm_forward_kernel[(n_rows,)](
                    Y, Y.stride(0),
                    X, X.stride(0),
                    W, b, r, mu,
                    n_cols, eps,
                    BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
                )
            ctx.eps = eps
            ctx.BLOCK_SIZE = BLOCK_SIZE
            ctx.num_warps = num_warps
            ctx.save_for_backward(X, W, b, r, mu)
            return Y.view(*shape)

        @staticmethod
        def backward(ctx, dY):
            shape = dY.shape
            dim = shape[-1]
            dY = dY.view(-1, dim)
            X, W, b, r, mu = ctx.saved_tensors
            n_rows, n_cols = dY.shape

            with torch_gpu_device(dY.device):
                _layernorm_backward_kernel[(n_rows,)](
                    dY, dY.stride(0),
                    X, X.stride(0),
                    W, b, r, mu,
                    n_cols, ctx.eps,
                    BLOCK_SIZE=ctx.BLOCK_SIZE, num_warps=ctx.num_warps,
                )
            dX = dY.view(*shape)
            return dX, None, None, None, None

    def flash_layernorm(module: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
        assert module.elementwise_affine is True
        W = module.weight
        bias = module.bias
        eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-5))
        return FlashLayernorm.apply(X, W, bias, eps)

    # ═══════════════════════════════════════════════════════
    # Triton RMSNorm Kernels
    # ═══════════════════════════════════════════════════════

    @triton.jit
    def _rms_forward_kernel(
        Y, Y_row_stride: tl.constexpr,
        X, X_row_stride: tl.constexpr,
        W, W_row_stride: tl.constexpr,
        r, r_row_stride: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        Y += row_idx * Y_row_stride
        X += row_idx * X_row_stride
        r += row_idx * r_row_stride

        X_row = tl.load(X + col_offsets, mask=mask, other=0).to(tl.float32)
        W_row = tl.load(W + col_offsets, mask=mask, other=0)

        row_var = tl.sum(X_row * X_row, axis=0) / n_cols
        inv_var = tl.math.rsqrt(row_var + eps)
        tl.store(r, inv_var)
        normed = X_row * inv_var
        normed = normed.to(W_row.dtype)
        output = normed * W_row
        tl.store(Y + col_offsets, output, mask=mask)

    @triton.jit
    def _gemma_rms_forward_kernel(
        Y, Y_row_stride: tl.constexpr,
        X, X_row_stride: tl.constexpr,
        W, W_row_stride: tl.constexpr,
        r, r_row_stride: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        Y += row_idx * Y_row_stride
        X += row_idx * X_row_stride
        r += row_idx * r_row_stride

        X_row = tl.load(X + col_offsets, mask=mask, other=0).to(tl.float32)
        W_row = tl.load(W + col_offsets, mask=mask, other=0).to(tl.float32)

        row_var = tl.sum(X_row * X_row, axis=0) / n_cols
        inv_var = tl.math.rsqrt(row_var + eps)
        tl.store(r, inv_var)
        normed = X_row * inv_var
        output = normed * (W_row + 1.0)
        tl.store(Y + col_offsets, output, mask=mask)

    def _rms_layernorm_backward(
        dY, dY_row_stride: tl.constexpr,
        dX, dX_row_stride: tl.constexpr,
        X, X_row_stride: tl.constexpr,
        W, W_row_stride: tl.constexpr,
        r, r_row_stride: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        GEMMA: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        dY += row_idx * dY_row_stride
        X += row_idx * X_row_stride
        r += row_idx * r_row_stride

        if GEMMA:
            dX += row_idx * dY_row_stride
        else:
            dX = dY

        dY_row = tl.load(dY + col_offsets, mask=mask, other=0).to(tl.float32)
        X_row = tl.load(X + col_offsets, mask=mask, other=0).to(tl.float32)
        W_row = tl.load(W + col_offsets, mask=mask, other=0).to(tl.float32)

        inv_var = tl.load(r).to(tl.float32)
        normed = X_row * inv_var

        if GEMMA:
            dY_W = dY_row * (W_row + 1.0)
        else:
            dY_W = dY_row * W_row

        rowsum_dY_normed = tl.sum(dY_W * normed, axis=0)
        output = inv_var / n_cols * (n_cols * dY_W - normed * rowsum_dY_normed)
        tl.store(dX + col_offsets, output, mask=mask)

    _rms_layernorm_backward = triton.jit(_rms_layernorm_backward)
    _rms_layernorm_backward = triton.heuristics(
        {"GEMMA": lambda args: bool(args["GEMMA"])}
    )(_rms_layernorm_backward)

    class FlashRMSNorm(torch.autograd.Function):
        """Flash RMSNorm — Triton 融合前向+反向 (支持 GEMMA 模式)"""

        @staticmethod
        def forward(ctx, X: torch.Tensor, W: torch.Tensor, eps: float, gemma: bool = False):
            shape = X.shape
            dim = shape[-1]
            X = X.reshape(-1, dim)
            n_rows, n_cols = X.shape
            BLOCK_SIZE, num_warps = calculate_settings(n_cols)
            device = X.device

            Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=device)
            r = torch.empty(n_rows, dtype=torch.float32, device=device)

            fx = _gemma_rms_forward_kernel if gemma else _rms_forward_kernel
            with torch_gpu_device(device):
                fx[(n_rows,)](
                    Y, Y.stride(0),
                    X, X.stride(0),
                    W, W.stride(0),
                    r, r.stride(0),
                    n_cols, eps,
                    BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
                )
            ctx.eps = eps
            ctx.BLOCK_SIZE = BLOCK_SIZE
            ctx.num_warps = num_warps
            ctx.GEMMA = gemma
            ctx.save_for_backward(X, W, r)
            return Y.view(*shape)

        @staticmethod
        def backward(ctx, dY: torch.Tensor):
            shape = dY.shape
            dim = shape[-1]
            dY = dY.reshape(-1, dim)
            X, W, r = ctx.saved_tensors
            n_rows, n_cols = dY.shape
            dX = torch.empty_like(dY) if ctx.GEMMA else dY

            with torch_gpu_device(dY.device):
                _rms_layernorm_backward[(n_rows,)](
                    dY, dY.stride(0),
                    dX, dX.stride(0),
                    X, X.stride(0),
                    W, W.stride(0),
                    r, r.stride(0),
                    n_cols, ctx.eps,
                    GEMMA=ctx.GEMMA,
                    BLOCK_SIZE=ctx.BLOCK_SIZE, num_warps=ctx.num_warps,
                )
            dX = dX.view(*shape)
            return dX, None, None, None

    @torch.compiler.disable
    def flash_rms_norm(module: torch.nn.Module, X: torch.Tensor, gemma: bool = False) -> torch.Tensor:
        W = module.weight
        eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-5))
        return FlashRMSNorm.apply(X, W, eps, gemma)

    def replace_all_norms_with_flash(model: torch.nn.Module) -> torch.nn.Module:
        patched = {"LayerNorm": 0, "RMSNorm": 0}

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.LayerNorm):
                if module.elementwise_affine:
                    module.forward = (
                        lambda self, x: flash_layernorm(self, x)
                    ).__get__(module, module.__class__)
                    patched["LayerNorm"] += 1

            if isinstance(module, torch.nn.RMSNorm):
                module.forward = (
                    lambda self, x: flash_rms_norm(self, x)
                ).__get__(module, module.__class__)
                patched["RMSNorm"] += 1

        return model
