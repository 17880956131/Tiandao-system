# P453 KV cache 量化落地专项（对齐 vLLM/Gemini KV 量化方向）

**状态**：已启用（默认关闭，配置驱动按需开启）| **编号**：P453（P452 后分配）
**日期**：2026-10-02 | **落点**：kv_cache.py / kv_cache_manager.py / unified_training.yaml

---

## 一、背景

用户分析抖音视频"谷歌 Gemini 4 把 KV cache 缓存优化到极致"，并结合项目现有显存
机制评估差距。结论：项目不缺前缀复用（radix_cache ≈ Gemini 隐式缓存），真正的短板
是 **KV cache 未量化**（现有 KV 全 bf16 存储）——这是 vLLM/Gemini 扩展长上下文、
降显存最直接的手段。本专项落地 KV cache INT8 量化。

## 二、项目现有显存/缓存机制（探查结论）

| 机制 | 位置 | 说明 |
|------|------|------|
| Radix 前缀复用 | `L2_0_tools/radix_cache.py` | token 级前缀树缓存复用（≈隐式缓存），已接线模型前向/生成 |
| 增量/交叉缓存 | `whole_brain/cache/.../kv_cache_manager.py` | KVCacheManager / CrossAttn
CacheManager（滑动窗口、变长） |
| 分页缓存 | 同上 | PagedKVCacheManager（vLLM PagedAttention 思路） |
| 连续批调度 | `L2_0_tools/inference/continuous_batch_scheduler.py` | vLLM 式迭代级调度 + KV 块池 + 前缀复用 |
| 梯度检查点 | `train_system/gradient_checkpoint.py` | 训练侧激活重算省显存 |

**缺口**：以上 KV cache 均以 bf16 全精度存储，无量化层。

## 三、方案（落地实现）

**1. `src/common/L2_0_tools/kv_cache.py`**
- `quantize_tensor` / `dequantize_tensor`：per-token（沿 head_dim）absmax 动态量化
- `quantize_kv` / `dequantize_kv`：对 (k,v) 对量化/反量化
- `_maybe_quant`：按配置对管理器启用量化（默认关闭）
- `create_kv_cache(..., quant=None)`：quant 传 kv_quant 配置段 / True / bits

**2. `src/whole_brain/cache/variants/kv_cache_manager.py`**（三管理器一致）
- `enable_quantization(bits)`：开启量化；`initialize()` 时自动量化存储
- `quantize_cache()`：k/v → INT8 存储 + scale，释放原 float（省显存）
- `dequantize_cache()` / `get_dequantized_layer_cache()`（Paged 用
  `get_dequantized_page`）：反量化回计算精度供前向使用

**3. `configs/services/training/unified/unified_training.yaml`** 加 `kv_quant` 段：
```yaml
kv_quant:
  enabled: false
  mode: int8
  bits: 8
```

**4. `src/common/L2_0_tools/radix_cache.py`**（实际运行的 KV cache = RadixKvCacheAdapter）
- `enable_quantization(bits)`：开启前缀缓存 KV 量化
- 插入（update / insert_kv）时量化 KV 为 INT8 存储（省显存）
- 读取（get_kv / longest_prefix_match）时反量化回计算精度
- 量化 KV 用 `("Q8", kq, ks, vq, vs)` 结构标记，dtype 在首次量化记录

**5. 运行链路接线（quant 传 kv_quant 配置）**
- `four_head_model.py`：`__init__` 与 `enable_radix_cache()` 创建 radix cache 时
  读 `_load_kv_quant_cfg()` 传 `quant`（失败降级 None）
- `continuous_batch_scheduler.py`：`__init__` 读 kv_quant 配置感知（KVBlockPool
  仅块索引记账、无 KV 张量，量化落在模型 KV cache）

## 四、验证（tmp/kv_quant_test.py，已验证后清理）

| 检查项 | 结果 |
|--------|------|
| py_compile | kv_cache.py / kv_cache_manager.py / radix_cache.py /
four_head_model.py / continuous_batch_scheduler.py 均通过 |
| 量化往返相对误差（KVCacheManager） | **0.57%**（<1% 达标） |
| 量化往返相对误差（Radix 前缀缓存） | **0.41%**（<1% 达标） |
| 显存节省 | **49.2%**（bf16→int8+scale） |
| KVCacheManager 量化存储 | k 转 int8、float 释放、反量化回 bf16 |
| Radix 前缀缓存 | 插入量化 / get_kv / longest_prefix_match 反量化，update 路径反量化 bf16 |
| 配置驱动 | kv_quant.enabled=false 不量化；quant=True 量化 |
| 架构审查 | 0 ERROR，无新增 WARNING |
| 行长 | kv_cache 196 / kv_cache_manager 585 / radix 448，本轮改动无新增超长 |
| **全脑模型实测**（FourHead 真实生成，同权重） | KV 存储 float32 104448B → int8+scale 29376B（**省 71.9%**）；量化与不量化生成输出完全一致；第二轮前缀命中加速 **2.38x**；hit_rate=0.50 reuse=0.52 |
| **实测发现并修复** | RadixKvCacheAdapter._q/_dq 原先只处理 dict，真实模型 KV 为 `[[(k,v)](layer)](loop)` list 结构 → 量化未生效；已支持 list/dict/Q8 递归，量化在真实生成路径生效 |

## 五、接线与使用

KV cache 创建走 `create_kv_cache`。要启用量化，调用方传入 `quant`（kv_quant 配置段
或 True）：
```python
from common.L2_0_tools.kv_cache import create_kv_cache
from common.L3_0_base.config.config_router import load_yaml_config
cfg = load_yaml_config("unified_training") or {}
mgr = create_kv_cache(num_layers=N, num_heads=H, head_dim=D,
                      max_seq_len=S, device=device, quant=cfg.get("kv_quant"))
```
前向读取用 `get_dequantized_layer_cache`（量化时自动反量化，计算精度不变）。

**已接线**：four_head 创建 radix cache 时传 quant（运行即量化）；continuous_batch
感知 kv_quant 配置。量化存储 + 前缀复用叠加，可在 16GB 显存下扩展上下文与并发。

## 六、状态

KV cache 量化工具 + 管理器支持 + Radix 前缀缓存量化 + 运行链路接线（four_head /
continuous_batch）已全部落地并验证。默认关闭（风险最小），按需在
`kv_quant.enabled: true` 开启。这是显存优化方向之一；显式缓存层、
KV 两层记忆压缩可另行专项。
