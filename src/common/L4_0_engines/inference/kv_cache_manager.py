"""KV Cache 管理器 — 从 ABot-World 提取并适配天道系统

提供流式推理的 KV 缓存管理能力：
  - KVCacheManager: 自注意力 KV 缓存（支持滑动窗口、变长序列、额外 token）
  - CrossAttnCacheManager: 交叉注意力 KV 缓存（支持文本条件注入）

来源: ABot-World-main/pipeline/causal_inference.py (Apache 2.0)
适配: 通用化接口，解耦特定模型结构，支持多种 Transformer 架构
"""

from typing import Optional, List, Dict
import torch


class KVCacheManager:
    """自注意力 KV 缓存管理器

    用于 Transformer 解码器的增量推理，避免重复计算历史 token 的 KV。

    Args:
        num_layers: Transformer 层数
        num_heads: 注意力头数
        head_dim: 每个头的维度
        max_seq_len: 最大缓存序列长度
        batch_size: 批次大小
        dtype: 数据类型
        device: 设备
        extra_tokens: 额外 token 数量（如 reference token 等）
        sliding_window_size: 滑动窗口大小，-1 表示不使用
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
        extra_tokens: int = 0,
        sliding_window_size: int = -1,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len + extra_tokens
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = device or torch.device("cpu")
        self.extra_tokens = extra_tokens
        self.sliding_window_size = sliding_window_size
        self._quantized = False
        self.quant_bits = 8

        self._cache: List[Dict[str, torch.Tensor]] = []
        self._initialized = False

    def initialize(self) -> None:
        """初始化 KV 缓存"""
        if self.sliding_window_size > 0:
            cache_size = self.sliding_window_size
        else:
            cache_size = self.max_seq_len

        self._cache = []
        for _ in range(self.num_layers):
            layer_cache = {
                "k": torch.zeros(
                    [self.batch_size, cache_size, self.num_heads, self.head_dim],
                    dtype=self.dtype,
                    device=self.device,
                ),
                "v": torch.zeros(
                    [self.batch_size, cache_size, self.num_heads, self.head_dim],
                    dtype=self.dtype,
                    device=self.device,
                ),
                "global_end_index": torch.tensor(
                    [0], dtype=torch.long, device=self.device
                ),
                "local_end_index": torch.tensor(
                    [0], dtype=torch.long, device=self.device
                ),
                "ref_token_len": torch.tensor(
                    [0], dtype=torch.long, device=self.device
                ),
            }
            self._cache.append(layer_cache)

        self._initialized = True
        if self._quantized:
            self.quantize_cache()

    def needs_reinit(
        self,
        batch_size: Optional[int] = None,
        extra_tokens: Optional[int] = None,
    ) -> bool:
        """检查是否需要重新初始化缓存

        Args:
            batch_size: 新的 batch size
            extra_tokens: 新的额外 token 数

        Returns:
            是否需要重新初始化
        """
        if not self._initialized:
            return True
        if batch_size is not None and batch_size != self.batch_size:
            return True
        if extra_tokens is not None and extra_tokens != self.extra_tokens:
            return True
        if not self._cache:
            return True
        if any("ref_token_len" not in c for c in self._cache):
            return True
        return False

    def reset(self, batch_size: Optional[int] = None) -> None:
        """重置缓存指针（不清空内存，只重置位置）

        Args:
            batch_size: 如果变化则重新初始化
        """
        if batch_size is not None and batch_size != self.batch_size:
            self.batch_size = batch_size
            self.initialize()
            return

        if not self._initialized:
            self.initialize()
            return

        for layer_cache in self._cache:
            layer_cache["global_end_index"].fill_(0)
            layer_cache["local_end_index"].fill_(0)
            layer_cache["ref_token_len"].fill_(0)

    def get_layer_cache(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """获取指定层的 KV 缓存

        Args:
            layer_idx: 层索引

        Returns:
            该层的缓存字典
        """
        if not self._initialized:
            self.initialize()
        return self._cache[layer_idx]

    def update_end_index(self, layer_idx: int, num_new_tokens: int) -> None:
        """更新指定层的结束位置指针

        Args:
            layer_idx: 层索引
            num_new_tokens: 新增的 token 数量
        """
        if not self._initialized:
            return
        layer_cache = self._cache[layer_idx]
        layer_cache["global_end_index"].add_(num_new_tokens)
        layer_cache["local_end_index"].add_(num_new_tokens)

    def set_ref_token_len(self, layer_idx: int, ref_len: int) -> None:
        """设置 reference token 长度

        Args:
            layer_idx: 层索引
            ref_len: reference token 长度
        """
        if not self._initialized:
            return
        self._cache[layer_idx]["ref_token_len"].fill_(ref_len)

    @property
    def current_len(self) -> int:
        """当前已缓存的序列长度"""
        if not self._initialized or not self._cache:
            return 0
        return int(self._cache[0]["global_end_index"].item())

    def clear(self) -> None:
        """清空缓存并释放内存"""
        self._cache = []
        self._initialized = False

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> None:
        """移动缓存到指定设备/数据类型

        Args:
            device: 目标设备
            dtype: 目标数据类型
        """
        if not self._initialized:
            self.device = device
            if dtype is not None:
                self.dtype = dtype
            return

        for layer_cache in self._cache:
            for key in ["k", "v"]:
                if dtype is not None:
                    layer_cache[key] = layer_cache[key].to(device=device, dtype=dtype)
                else:
                    layer_cache[key] = layer_cache[key].to(device=device)
            layer_cache["global_end_index"] = layer_cache["global_end_index"].to(device=device)
            layer_cache["local_end_index"] = layer_cache["local_end_index"].to(device=device)
            layer_cache["ref_token_len"] = layer_cache["ref_token_len"].to(device=device)

        self.device = device
        if dtype is not None:
            self.dtype = dtype

    # ─────────────────────────────────────────────────────────────
    # [P453] KV cache 量化（对齐 vLLM/Gemini KV 量化方向）
    # 存储用 INT8 省显存（≈bf16 一半），读取反量化回计算精度。
    # 默认关闭，仅显式 enable_quantization 后生效（配置驱动）。
    # ─────────────────────────────────────────────────────────────
    def enable_quantization(self, bits: int = 8) -> None:
        """开启 KV cache 量化（INT8 存储省显存，读取反量化）。"""
        self.quant_bits = int(bits)
        self._quantized = True
        if self._initialized and self._cache:
            self.quantize_cache()

    def quantize_cache(self) -> None:
        """把每层 k/v 量化成 INT8 存储（+scale），释放原 float 以省显存。"""
        from common.L2_0_tools.kv_cache import quantize_tensor
        for layer in self._cache:
            if layer.get("_quantized"):
                continue
            kq, ks = quantize_tensor(layer["k"], self.quant_bits)
            vq, vs = quantize_tensor(layer["v"], self.quant_bits)
            layer["k_quant"], layer["k_scale"] = kq, ks
            layer["v_quant"], layer["v_scale"] = vq, vs
            del layer["k"], layer["v"]   # 释放 float，省显存
            layer["_quantized"] = True

    def dequantize_cache(self) -> None:
        """把量化缓存反量化回计算精度（k/v 浮点，供需要 float 的场景）。"""
        from common.L2_0_tools.kv_cache import dequantize_tensor
        for layer in self._cache:
            if not layer.get("_quantized"):
                continue
            layer["k"] = dequantize_tensor(layer["k_quant"], layer["k_scale"], self.dtype)
            layer["v"] = dequantize_tensor(layer["v_quant"], layer["v_scale"], self.dtype)
            del layer["k_quant"], layer["k_scale"], layer["v_quant"], layer["v_scale"]
            layer["_quantized"] = False

    def get_dequantized_layer_cache(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """获取层缓存；若已量化则返回反量化后的 float KV 副本供前向使用。

        Returns:
            层缓存 dict（k/v 为 float 计算精度，未量化时原样返回）。
        """
        layer = self.get_layer_cache(layer_idx)
        if not layer.get("_quantized"):
            return layer
        from common.L2_0_tools.kv_cache import dequantize_tensor
        out = dict(layer)
        out["k"] = dequantize_tensor(layer["k_quant"], layer["k_scale"], self.dtype)
        out["v"] = dequantize_tensor(layer["v_quant"], layer["v_scale"], self.dtype)
        return out

    def merge_sequence_kv(
        self,
        layer_idx: int,
        merge_ratio: float = 0.5,
        sim_threshold: float = 0.85,
    ) -> Dict[str, float]:
        """[HCA 式] 序列级 KV 条目合并：相邻高相似 token 的 KV 合并为一条压缩条目。

        参考 DeepSeek-V4 Heavily Compressed Attention 思路：将一组 token 的 KV
        合并为单条压缩条目，显著降低长上下文 KV 缓存内存占用。

        Args:
            layer_idx: 层索引
            merge_ratio: 最多合并比例（0-1；0=关闭），一次最多合并 ceil(end×ratio) 条
            sim_threshold: 相邻 token K 的 cos 相似度阈值，高于则视为可合并

        Returns:
            统计 dict：{before_len, after_len, merged, saved_ratio}
            说明：多 batch 场景按 batch 0 计算相似度（项目推理默认 batch_size=1）。
        """
        layer = self._cache[layer_idx]
        end = int(layer["global_end_index"].item())
        if end <= 2 or merge_ratio <= 0:
            return {"before_len": end, "after_len": end, "merged": 0, "saved_ratio": 0.0}

        was_quantized = layer.get("_quantized", False)
        if was_quantized:
            from common.L2_0_tools.kv_cache import dequantize_tensor
            # scale 为全量缓存形状，须先全量反量化再切片有效段
            k = dequantize_tensor(layer["k_quant"], layer["k_scale"], self.dtype)[:, :end]
            v = dequantize_tensor(layer["v_quant"], layer["v_scale"], self.dtype)[:, :end]
        else:
            k = layer["k"][:, :end]
            v = layer["v"][:, :end]

        # 相邻 token 的 K 相似度（多头平均）：[B, seq-1]
        kf = k.float()
        kn = kf / (kf.norm(dim=-1, keepdim=True) + 1e-6)
        cos = (kn[:, :-1] * kn[:, 1:]).mean(dim=(-1, -2))
        max_merge = max(0, int(end * merge_ratio))

        # 贪心合并：按相似度从高到低，已用位置跳过（一次合并两条，不连锁）
        used: set = set()
        merged_idx: list = []
        order = torch.argsort(cos[0], descending=True)
        for i in order.tolist():
            if len(merged_idx) >= max_merge:
                break
            if i in used or (i + 1) in used:
                continue
            if (i - 1) in used:
                continue  # 避免与前一条已合并位置冲突
            merged_idx.append(i)
            used.add(i)
            used.add(i + 1)
        if not merged_idx:
            return {"before_len": end, "after_len": end, "merged": 0, "saved_ratio": 0.0}

        # 按原序列顺序重排：被合并位置输出均值条目，其余原样
        out_k: list = []
        out_v: list = []
        pos = 0
        while pos < end:
            if pos in merged_idx:
                out_k.append((k[:, pos] + k[:, pos + 1]) / 2)
                out_v.append((v[:, pos] + v[:, pos + 1]) / 2)
                pos += 2
            else:
                out_k.append(k[:, pos])
                out_v.append(v[:, pos])
                pos += 1
        new_k = torch.stack(out_k, dim=1).to(self.dtype)
        new_v = torch.stack(out_v, dim=1).to(self.dtype)
        new_len = int(new_k.shape[1])

        # 写回缓存并清零尾部（量化态：合并结果重新量化写回 k_quant/v_quant，保持省显存）
        if was_quantized:
            from common.L2_0_tools.kv_cache import quantize_tensor
            layer["k_quant"], layer["k_scale"] = quantize_tensor(new_k, self.quant_bits)
            layer["v_quant"], layer["v_scale"] = quantize_tensor(new_v, self.quant_bits)
            layer["_quantized"] = True
        else:
            layer["k"][:, :new_len] = new_k
            layer["v"][:, :new_len] = new_v
            if new_len < end:
                layer["k"][:, new_len:end].zero_()
                layer["v"][:, new_len:end].zero_()
        layer["global_end_index"].fill_(new_len)

        return {
            "before_len": end,
            "after_len": new_len,
            "merged": len(merged_idx),
            "saved_ratio": round(1.0 - new_len / end, 4),
        }


class CrossAttnCacheManager:
    """交叉注意力 KV 缓存管理器

    用于文本条件等跨模态注入的交叉注意力缓存。

    Args:
        num_layers: Transformer 层数
        num_heads: 注意力头数
        head_dim: 每个头的维度
        max_ctx_len: 最大条件序列长度
        batch_size: 批次大小
        dtype: 数据类型
        device: 设备
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_ctx_len: int = 512,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_ctx_len = max_ctx_len
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = device or torch.device("cpu")
        self._quantized = False
        self.quant_bits = 8

        self._cache: List[Dict[str, torch.Tensor]] = []
        self._initialized = False

    def initialize(self) -> None:
        """初始化交叉注意力缓存"""
        self._cache = []
        for _ in range(self.num_layers):
            layer_cache = {
                "k": torch.zeros(
                    [self.batch_size, self.max_ctx_len, self.num_heads, self.head_dim],
                    dtype=self.dtype,
                    device=self.device,
                ),
                "v": torch.zeros(
                    [self.batch_size, self.max_ctx_len, self.num_heads, self.head_dim],
                    dtype=self.dtype,
                    device=self.device,
                ),
                "is_init": False,
            }
            self._cache.append(layer_cache)

        self._initialized = True
        if self._quantized:
            self.quantize_cache()

    def reset(self, batch_size: Optional[int] = None) -> None:
        """重置缓存（标记为未初始化，下次使用时重建）

        Args:
            batch_size: 如果变化则重新初始化
        """
        if batch_size is not None and batch_size != self.batch_size:
            self.batch_size = batch_size
            self.initialize()
            return

        if not self._initialized:
            self.initialize()
            return

        for layer_cache in self._cache:
            layer_cache["is_init"] = False

    def get_layer_cache(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """获取指定层的交叉注意力缓存

        Args:
            layer_idx: 层索引

        Returns:
            该层的缓存字典
        """
        if not self._initialized:
            self.initialize()
        return self._cache[layer_idx]

    def mark_initialized(self, layer_idx: int) -> None:
        """标记指定层的缓存已初始化

        Args:
            layer_idx: 层索引
        """
        if not self._initialized:
            return
        self._cache[layer_idx]["is_init"] = True

    def is_initialized(self, layer_idx: int) -> bool:
        """检查指定层的缓存是否已初始化

        Args:
            layer_idx: 层索引

        Returns:
            是否已初始化
        """
        if not self._initialized:
            return False
        return self._cache[layer_idx]["is_init"]

    def clear(self) -> None:
        """清空缓存并释放内存"""
        self._cache = []
        self._initialized = False

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> None:
        """移动缓存到指定设备/数据类型

        Args:
            device: 目标设备
            dtype: 目标数据类型
        """
        if not self._initialized:
            self.device = device
            if dtype is not None:
                self.dtype = dtype
            return

        for layer_cache in self._cache:
            for key in ["k", "v"]:
                if dtype is not None:
                    layer_cache[key] = layer_cache[key].to(device=device, dtype=dtype)
                else:
                    layer_cache[key] = layer_cache[key].to(device=device)

        self.device = device
        if dtype is not None:
            self.dtype = dtype

    # ─────────────────────────────────────────────────────────────
    # [P453] KV cache 量化（同 KVCacheManager，见上）
    # ─────────────────────────────────────────────────────────────
    def enable_quantization(self, bits: int = 8) -> None:
        self.quant_bits = int(bits)
        self._quantized = True
        if self._initialized and self._cache:
            self.quantize_cache()

    def quantize_cache(self) -> None:
        from common.L2_0_tools.kv_cache import quantize_tensor
        for layer in self._cache:
            if layer.get("_quantized"):
                continue
            kq, ks = quantize_tensor(layer["k"], self.quant_bits)
            vq, vs = quantize_tensor(layer["v"], self.quant_bits)
            layer["k_quant"], layer["k_scale"] = kq, ks
            layer["v_quant"], layer["v_scale"] = vq, vs
            del layer["k"], layer["v"]
            layer["_quantized"] = True

    def dequantize_cache(self) -> None:
        from common.L2_0_tools.kv_cache import dequantize_tensor
        for layer in self._cache:
            if not layer.get("_quantized"):
                continue
            layer["k"] = dequantize_tensor(layer["k_quant"], layer["k_scale"], self.dtype)
            layer["v"] = dequantize_tensor(layer["v_quant"], layer["v_scale"], self.dtype)
            del layer["k_quant"], layer["k_scale"], layer["v_quant"], layer["v_scale"]
            layer["_quantized"] = False

    def get_dequantized_layer_cache(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        layer = self.get_layer_cache(layer_idx)
        if not layer.get("_quantized"):
            return layer
        from common.L2_0_tools.kv_cache import dequantize_tensor
        out = dict(layer)
        out["k"] = dequantize_tensor(layer["k_quant"], layer["k_scale"], self.dtype)
        out["v"] = dequantize_tensor(layer["v_quant"], layer["v_scale"], self.dtype)
        return out


class PagedKVCacheManager:
    """分页式KV缓存管理器（Paged KV Cache）

    参考vLLM的PagedAttention设计：
    - 把KV缓存分成一页一页的，每页固定大小
    - 这样可以更高效地利用显存！没有碎片！
    - 批处理的时候好管理！

    Args:
        num_layers: Transformer层数
        num_heads: 注意力头数
        head_dim: 每个头的维度
        page_size: 每页大小（多少个token）
        max_num_pages: 最大页数
        batch_size: 批次大小
        dtype: 数据类型
        device: 设备
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        page_size: int = 64,
        max_num_pages: int = 128,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.max_num_pages = max_num_pages
        self.batch_size = batch_size
        self.dtype = dtype
        self.device = device or torch.device("cpu")
        self._quantized = False
        self.quant_bits = 8

        # 每个层的分页缓存：是一个列表，每个元素是一页
        self._page_table: List[List[Dict[str, torch.Tensor]]] = []
        self._initialized = False

    def initialize(self) -> None:
        """初始化分页KV缓存"""
        self._page_table = []
        for _ in range(self.num_layers):
            layer_pages = []
            for _ in range(self.max_num_pages):
                page = {
                    "k": torch.zeros(
                        [self.batch_size, self.page_size, self.num_heads, self.head_dim],
                        dtype=self.dtype,
                        device=self.device,
                    ),
                    "v": torch.zeros(
                        [self.batch_size, self.page_size, self.num_heads, self.head_dim],
                        dtype=self.dtype,
                        device=self.device,
                    ),
                }
                layer_pages.append(page)
            self._page_table.append(layer_pages)

        self._initialized = True
        if self._quantized:
            self.quantize_cache()

    @property
    def max_seq_len(self) -> int:
        """最大序列长度"""
        return self.max_num_pages * self.page_size

    def reset(self) -> None:
        """重置缓存指针"""
        # 分页KV缓存的reset很简单，只要重置页表指针就行！
        # 不用清空内存！
        pass

    def get_layer_pages(self, layer_idx: int) -> List[Dict[str, torch.Tensor]]:
        """获取指定层的所有页"""
        if not self._initialized:
            self.initialize()
        return self._page_table[layer_idx]

    # ─────────────────────────────────────────────────────────────
    # [P453] KV cache 量化（同 KVCacheManager，页级 k/v 量化）
    # ─────────────────────────────────────────────────────────────
    def enable_quantization(self, bits: int = 8) -> None:
        self.quant_bits = int(bits)
        self._quantized = True
        if self._initialized and self._page_table:
            self.quantize_cache()

    def quantize_cache(self) -> None:
        from common.L2_0_tools.kv_cache import quantize_tensor
        for layer_pages in self._page_table:
            for page in layer_pages:
                if page.get("_quantized"):
                    continue
                kq, ks = quantize_tensor(page["k"], self.quant_bits)
                vq, vs = quantize_tensor(page["v"], self.quant_bits)
                page["k_quant"], page["k_scale"] = kq, ks
                page["v_quant"], page["v_scale"] = vq, vs
                del page["k"], page["v"]
                page["_quantized"] = True

    def dequantize_cache(self) -> None:
        from common.L2_0_tools.kv_cache import dequantize_tensor
        for layer_pages in self._page_table:
            for page in layer_pages:
                if not page.get("_quantized"):
                    continue
                page["k"] = dequantize_tensor(page["k_quant"], page["k_scale"], self.dtype)
                page["v"] = dequantize_tensor(page["v_quant"], page["v_scale"], self.dtype)
                del page["k_quant"], page["k_scale"], page["v_quant"], page["v_scale"]
                page["_quantized"] = False

    def get_dequantized_page(self, layer_idx: int, page_idx: int) -> Dict[str, torch.Tensor]:
        """获取指定页；若已量化则返回反量化后的 float KV。"""
        page = self._page_table[layer_idx][page_idx]
        if not page.get("_quantized"):
            return page
        from common.L2_0_tools.kv_cache import dequantize_tensor
        out = dict(page)
        out["k"] = dequantize_tensor(page["k_quant"], page["k_scale"], self.dtype)
        out["v"] = dequantize_tensor(page["v_quant"], page["v_scale"], self.dtype)
        return out

