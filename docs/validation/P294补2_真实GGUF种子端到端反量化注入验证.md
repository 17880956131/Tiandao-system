# P294-补2 真实 GGUF 种子端到端反量化注入验证

> ⚠️ **历史文档标记**
> 本文档为历史验证记录，其中描述的`data/seeds/`目录结构已失效。
> 当前模型文件已统一存储在`data/models/`下，GGUF模型在`data/models/gguf/`。
> 详见 [DOCUMENT_STATUS.md](../DOCUMENT_STATUS.md) 和 [P311_数据目录治理专项方案.md](P311_数据目录治理专项方案.md)。


| 项 | 内容 |
|---|---|
| 编号 | P294-补2 |
| 类型 | 端到端实测（补强 P294/P294-补，回答「data/seeds 的真实 GGUF 能否真正落进模型」）|
| 触发 | 用户「`data` 查找一下，这些模型文件究竟跑哪里去了」→「执行验证」|
| 方法 | 对 `data/seeds/` 全部 9 个真实 `.gguf` 做架构指纹 + GGUF 头部读取；再选最小语言种子 `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` 走完整生产链路：`gguf_to_state_dict`（真反量化）→ `adapt_state_dict_to_model`（映射/适配）→ `inject_pretrained_weights`（`load_state_dict`）→ 实测参数是否被真实覆盖 |
| 脚本 | `scripts/verify_gguf_injection_e2e.py` |
| 结果 | **PASS=19  FAIL=0** |
| 结论 | 真实 GGUF 权重**能端到端真落进** `SelfAssemblingModel`：290 张量 Q4_K_M→float32 全有限，注入覆盖 278 个真实参数；语言种子架构指纹 0.97 直通，unknown 架构（mmproj）被 `need_confirm` 门正确挡下 |

---

## 一、结论先行

1. **"模型文件不见了"是误解**：`data/seeds/` 实有 9 个真实 `.gguf`（约 6.65 GB），
   被 `.gitignore:89:data/seeds/`（及 `.gitignore:85 *.gguf`）排除，目录/版本列举只见被跟踪文件，
   故只看到 `provenance/provenance_db.json`。
2. **语言种子可正常注入**：6 个语言种子全部识别为已知架构（qwen/mistral/gemma），
   `confidence=0.97`、`user_confirmation_required=False`，**不被 `need_confirm` 门拦截**。
3. **端到端真跑通**：以 `Qwen2.5-0.5B` 为例，真反量化 290 张量 → 注入覆盖 **278 个模型参数**。
4. **未知架构被正确隔离**：3 个 `mmproj` 视觉投影判为 `unknown`（conf=0.30），
   走 `need_confirm` 兜底跳过注入（`skipped_reason=unknown_arch_or_low_confidence`）。

> 修正 P294-补 中的旧判断「`data/seeds/` 无任何 `.gguf`」——该判断有误，见 `P294补_…md` 勘误段。

## 二、A 阶段：真实种子指纹与 GGUF 头部（9/9 全通过）

| 种子 | 张量数 | 量化类型 | 架构 | conf | need_confirm | d_model | n_layers | n_heads | vocab |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct-Q4_K_M | 290 | F32/Q4_K/Q5_0 | qwen | 0.97 | False | 896 | 24 | 14 | 151646 |
| Qwen3-0.6B-Q4_K_M | 311 | F32/Q4_K/Q6_K | qwen | 0.97 | False | 1024 | 28 | 16 | 151646 |
| Qwen_Qwen3.5-0.8B-Q3_K_M | 335 | F32/Q3_K/Q4_K | qwen | 0.97 | False | 1024 | 25 | 8 | 151646 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M | 339 | F32/Q4_K/Q6_K | qwen | 0.97 | False | 1536 | 28 | 12 | 151646 |
| Ministral-3-3B-Reasoning-2512-Q4_K_M | 236 | F32/Q4_K/Q6_K | mistral | 0.97 | False | 3072 | 26 | 32 | 131072 |
| embeddinggemma-300m-Q4_0 | 314 | F32/Q4_0/Q8_0 | gemma | 0.97 | False | 768 | 24 | 3 | 151646 |
| mmproj-Qwen_Qwen3.5-0.8B-f16 | 154 | F16/F32 | unknown | 0.30 | **True** | — | — | — | — |
| mmproj-Ministral-3-3B-…-F16 | 223 | F16/F32 | unknown | 0.30 | **True** | — | — | — | — |
| mmproj-gemma-4-E2B-it-BF16 | 1411 | BF16/F32 | unknown | 0.30 | **True** | — | — | — | — |

- **A2（6/6）**：语言种子全部落在已知架构族且 `conf≥0.90`、`need_confirm=False`。
- **A3（3/3）**：mmproj 视觉投影判为 `unknown`/需确认——它们不是 decoder-only LM，
  本就不应走语言注入（另有 `inject_mmproj_weights` 专用路径），指纹层正确隔离。
- **A4（9/9）**：每个 GGUF 头部可读，张量数>0 且量化类型齐全。

## 三、B 阶段：真实端到端反量化注入（最小语言种子）

种子：`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`（397.8 MB）。

| 步骤 | 实测值 |
|---|---|
| B1 提取 specs | `d_model=896, n_heads=14, n_layers=24, vocab=151936, arch=qwen(0.97)` |
| B2 目标模型 | 参数量 **285,944,947**，`core_encoder` 实际层数 23 |
| B3 真反量化 | **290 张量 / 494,032,768 参数**，`dtype=float32` **290/290**，数值全有限；`quant=Q4_K_M` |
| B4 注入命中 | `success=True`，**mapped=208 / loaded=279 / adapted=70** |
| B5 参数覆盖 | **278 个模型参数被真实覆盖**（embedding、`core_encoder.N.fha._inner.W_Q/W_K/out_proj`…）|
| B6 覆盖后数值 | 全部有限（无 NaN/Inf），`bad=0` |
| B7 need_confirm 门 | 注入 `mmproj-Qwen3.5-f16.gguf` → `skipped_reason=unknown_arch_or_low_confidence`，`loaded=0` |

**B5 覆盖示例**：
```
layers.embedding.weight
layers.core_encoder.0.fha._inner.W_Q.weight / .bias
layers.core_encoder.0.fha._inner.out_proj.weight
layers.core_encoder.0.fha._inner.W_K.weight / .bias
```

## 四、链路机理说明（为什么能落进去）

1. **真反量化**：`extractors.extract_gguf` 对每个张量调 `gguf.dequantize(t.data, qtype)`
   统一转为 float32（非 F32 才反量化），因此无需感知 Q4_K_M/Q3_K/Q8_0 等具体类型。
2. **架构指纹前置**：`gguf_to_state_dict` 先用 `ArchitectureFingerprint._probe_gguf`
   （只读 metadata + 前 10 个张量名）判架构；`unknown 或 conf<0.50` → `need_confirm=True`。
3. **`need_confirm` 门**：`inject_pretrained_weights` 在真正提取全量前检查该标志，
   True → 直接返回 `skipped_reason=unknown_arch_or_low_confidence`（空注入，不崩溃）。
4. **映射与适配**：`adapt_state_dict_to_model` 完成
   `_preprocess_external_state_dict`（QKV 拆分 + 多层比例映射）→ 语义名映射 →
   `_adapt_weight_to_shape`（SVD 降列 / 零填充 / 行采样 / 行重复）→ `load_state_dict(strict=False)`。
5. **循环后处理**：`_post_process_cycle_weights` 按需把 `W_Q`/`q_norm` 拆为 `*_cycle_i`。

## 五、对"第三方权重为何没发挥作用"的实测澄清

- **对已知架构的语言种子**：不存在"没起作用"——指纹 0.97 直通，注入覆盖 278 个真实参数。
  此前"没起作用"的表象，主因是**误以为 `data/seeds/` 为空**（`.gitignore` 隐藏所致），
  遂未走真实种子注入；而非注入链路失效。
- **对 unknown 架构文件（含 mmproj）**：`need_confirm` 门会**主动跳过**注入，
  这是设计上的兜底（自组装方案 §3.3）。若确有需要，可将其 `user_confirmation_required`
  置 False 后强制注入。

## 六、复现方式

```powershell
$env:PYTHONPATH="src"
.venv\Scripts\python.exe scripts\verify_gguf_injection_e2e.py
```

预期输出末尾：`结果: PASS=19  FAIL=0`。
