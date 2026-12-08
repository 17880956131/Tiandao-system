# whole_brain norm — 归一化层金字塔沉积
from whole_brain.norm.variants.fp32_rmsnorm import FP32RMSNorm, replace_rmsnorm_with_fp32

try:
    from whole_brain.norm.variants.flash_norm import (
        FlashLayernorm,
        FlashRMSNorm,
        flash_layernorm,
        flash_rms_norm,
        replace_all_norms_with_flash,
    )
except ImportError:
    FlashLayernorm = None  # type: ignore
    FlashRMSNorm = None  # type: ignore
    flash_layernorm = None  # type: ignore
    flash_rms_norm = None  # type: ignore
    replace_all_norms_with_flash = None  # type: ignore
