# whole_brain rope — 位置编码层金字塔沉积
try:
    from whole_brain.rope.variants.flash_rope import FlashRoPETransposed
except ImportError:
    FlashRoPETransposed = None  # type: ignore
