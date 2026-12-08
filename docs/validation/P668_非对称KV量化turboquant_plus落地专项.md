# P668 非对称 KV 量化落地专项（turboquant_plus：K 保精度 / V 狠压 + WHT 旋转高斯化）

> 建立：2026-10-12 ｜ 提交：`9afdefda` ｜ 阶段：**能力储备（enabled=false，非实战打开）**
> 落点：`src/common/L2_0_tools/kv_cache.py`、`src/common/L2_0_tools/radix_cache.py`、`configs/services/training/unified/unified_training.yaml`
> 上游：L1a 核验（`kv_cache.py`/`radix_cache.py` git 干净可写；现有量化消费链 `radix_cache._q → quantize_kv → _maybe_quant → enable_quantization`）

---

## 一、背景与思想（turboquant_plus）

P453 落地的 KV cache 量化是 **K/V 对称同 bit**（k/v 都 8bit，per-row absmax）。turboquant_plus 思想做两点升级：

1. **K/V 非对称位宽**：注意力里 **Query 与 Key 的点积对误差敏感（K 保精度，大位宽）**，而 **Value 只是被注意力权重加权求和（V 可狠压，小位宽）**。把 V 压到 4bit、K 保持 8bit，在几乎不掉注意力质量的前提下把 KV 显存进一步压下来。
2. **WHT（Walsh-Hadamard Transform）旋转高斯化**：V 的原始分布往往长尾/偏斜，低 bit 量化时 outlier 主导 scale、挤占量化动态范围。量化前先对 V 做一次**正交 Hadamard 旋转**，把分布搅成近似高斯/各向同性（outlier 被打散到所有维度），低 bit 量化误差更均匀；量化-反量化后再用同一正交阵旋回。旋转本身**无损可逆**（与量化误差解耦）。
3. **zero-point 非对称量化**：相比 absmax 对称（以 0 为中心），per-row min/max affine（q=round(t/scale+zp)）对非对称分布更贴合，实测 K 8bit 非对称误差略小于对称。

## 二、与 P556 权重 QAT 的正交关系

- **P556**：权重侧（weight）统一计算图量化形态常驻 + 第三方权重推理态 + QAT（fake_quant + STE），作用在**模型权重参数**上。
- **P668**：KV cache 侧（激活缓存 K/V）推理态显存压缩，作用在**推理期 KV 激活缓存**上，不动权重、不进训练计算图。
- 两者**作用对象正交**（权重 vs KV 激活）、**阶段正交**（QAT 训练 vs 推理缓存），可同时开启互不干扰。P668 默认 `enabled=false`，与 P453 `kv_quant` 门控也正交（独立配置段，互不覆盖）。

## 三、实现细节（函数签名变更，全部向后兼容）

### kv_cache.py

| 函数 | 变更 | 向后兼容 |
|------|------|---------|
| `quantize_tensor(t, bits=8, asymmetric=False)` | 新增 `asymmetric` 开关；False=旧 per-row absmax 对称返回 `(quant, scale)`；True=per-row zero-point affine 返回 `(quant, scale, zp)` | 默认 `asymmetric=False` → 返回与计算**逐值一致** |
| `dequantize_tensor(quant, scale, dtype, zp=None)` | 新增 `zp`；`zp=None` → `quant*scale`（旧行为）；`zp` 给定 → `(quant-zp)*scale` | 现有 12 处 `dequantize_tensor(q,s,dtype)` 调用（kv_cache_manager.py 等）签名不变 |
| `quantize_kv(k, v, bits=8, k_bits=None, v_bits=None, asymmetric=False, wht=False)` | 新增 K/V 独立位宽 + WHT + 非对称；返回 7 元组 `(kq,ks,vq,vs,kzp,vzp,v_wht)`（对称路径 kzp/vzp=None） | `quantize_kv(k,v,8)` → k/v 均 8bit 对称，前 4 元组逐值一致 |
| `dequantize_kv(..., kzp=None, vzp=None, v_wht=None)` | 新增 zp + V 的 WHT 反旋回参数（默认 None） | 无外部调用方，仅库内 |
| `_hadamard_matrix(n)` / `wht_rotate(t)` / `wht_inverse(rot, meta)` | 新增：Sylvester 递归生成 n=2^k Hadamard，正交归一化使 `H·Hᵀ=I`；head_dim 非 2^k 零填充到下一 2^k | 新增函数，零影响 |
| `load_asymmetric_kv_quant_config()` | 新增：读 unified_training.yaml `asymmetric_kv_quant` 段，失败降级 disabled | 新增函数 |

> **踩坑记录**：`quantize_kv` 的布尔参数初版命名 `wht_rotate`，与模块级函数 `wht_rotate()` 同名遮蔽（`TypeError: 'bool' object is not callable`），改名 `wht` 解决。

### radix_cache.py

| 位置 | 变更 | 向后兼容 |
|------|------|---------|
| `__init__` | 新增 `self._asym=None` | 新增字段 |
| `enable_quantization(bits=8, asym_cfg=None)` | 新增 `asym_cfg`；None/`enabled=false` → `self._asym=None` 走旧路径 | `enable_quantization(8)` 旧调用不变 |
| `_q(kv)` | `self._asym is None` → 旧路径产 `("Q8",kq,ks,vq,vs)` 5-tuple（字节级零回归）；否则产 8-tuple `("Q8",kq,ks,vq,vs,kzp,vzp,vwht)` | 旧对称路径输出与改前一致 |
| `_dq(qkv)` | 兼容 5-tuple（旧对称）与 8-tuple（非对称+WHT 反旋回） | 旧 5-tuple 反量化不变 |

### _maybe_quant 接线（kv_cache.py）

启用量化时读 `load_asymmetric_kv_quant_config()`，调 `mgr.enable_quantization(bits, asym_cfg=asym)`；老 manager（如 kv_cache_manager.py 的 `enable_quantization(self, bits=8)`）不收 `asym_cfg` → `TypeError` 回落旧 `enable_quantization(bits)`。**asym disabled 时完全走原逻辑。**

## 四、配置段（unified_training.yaml，默认关闭）

```yaml
asymmetric_kv_quant:
  enabled: false          # 默认关闭，零影响基线
  k_bits: 8
  v_bits: 4               # V 狠压
  wht_rotate: true        # WHT 旋转高斯化
  asymmetric: true        # zero-point 非对称
```

与 P453 `kv_quant{enabled,mode,bits}` 正交，独立门控；`enabled=false` 时 `_maybe_quant`/`_q`/`_dq` 全部走旧对称路径。

## 五、装配级验证（CPU，tmp/l1b_asym_kv_verify.py，21/21 PASS）

| 项 | 结果 |
|----|------|
| Hadamard 正交 `H·Hᵀ=I` | n=64 max_err=0（精确），n=128 max_err=5.96e-08 |
| WHT 可逆（无量化） | D=64→8.34e-07，D=60(填充)→1.43e-06，D=32→7.15e-07 |
| K 对称8bit rel_err | 0.00587 |
| K 非对称8bit rel_err | 0.00529（**非对称 ≤ 对称**） |
| V 对称4bit rel_err | 0.10796 |
| V 非对称4bit rel_err | 0.09153 |
| V4bit/K8bit 误差比 | **18.4x**（V 狠压的量级差异可观察） |
| 整链 K(8bit保精度) rel_err | 0.00529 |
| 整链 V(4bit+WHT) | rel_err=0.09227，**cosine=0.99578** |
| 零回归 E1–E6 | quant/scale 逐值一致，max_diff=0.00（含 quantize_tensor/dequantize_tensor/quantize_kv 默认路径 vs 旧公式） |
| 配置门控 E7 | `enabled=False, wht_rotate=True, asymmetric=True` 正确读出 |
| radix 链路冒烟 | 旧对称 5-tuple / 非对称 8-tuple roundtrip 均跑通；链路 V(4bit+WHT) cosine=0.9960 |

## 六、验证命令与产物

- `pytest tests/perf/test_verify_basic_loss_fix.py tests/test_smoke.py` → **653 passed in 76.03s**（与基线一致，零回归）
- `python scripts/architecture_audit.py` → CRITICAL 0 / ERROR 2（均为既有硬件注册，非本改动）/ WARNING 2（training_engine.py、dashboard.py 行数，既有，非本改动）→ **零新增**；本改动文件 kv_cache.py=579 行、radix_cache.py=473 行（≤1000）
- pre-commit：Change Impact / Layer Taxonomy / TrainableComponent Contract / Config Sync Gate 全 **Passed**
- 验证脚本：`tmp/l1b_asym_kv_verify.py`（输出 `tmp/l1b_asym_kv_verify_output.txt`）

## 七、诚实声明（机制活性）

- **L1a 核验结论引用**：当前 KV 量化机制**真实活着 0 个**——`create_kv_cache(radix=True, quant=...)` 在主训练链路上未被实战触发，P453 量化能力处于"已落地但未被主循环消费"状态。
- **P668 是能力储备，非实战打开**：`asymmetric_kv_quant.enabled=false` 默认关，本次仅完成非对称量化能力的**代码落地 + 装配验证 + 配置门控**，未在真实训练/推理链路打开。未来若要实战，需先确认 `create_kv_cache(quant=...)` 被主链路消费（即让 P453 先"活着"），再开本段。
- 不夸大：上述 cosine/误差数字是**合成随机张量**的装配级证据，不是真实模型注意力质量的端到端验证。
