# P1054 lazy_build 下权重反量化与反序列化路径隔离回归专项

> **溯源署名（规则U）**：作者=TRAE 实现线 AI 代理；生成模型=运行时版本不可见（不编造模型名）；生成日期=2026-12-01；事实来源=本线只读代码核查 + 隔离态 `pytest tests/common/L2_0_tools/seeds/test_weight_deserialize_paths.py` 9 例实测（本机 `.venv` torch 2.14.1+xpu / numpy 2.2.6 / gguf 可用）。
> **编号核验（规则M）**：`scripts/allocate_p_number.py --next` = 1054；全仓 `P1054` 文档/引用检索为 0，无撞号。

---

## 一、断点（改动前事实）

`lazy_build=true`（`configs/services/training/unified/unified_training.yaml:62`）下，装配期不构造 `WholeBrainTrainer`、不反量化标准语言 1.5B；标准层延迟到协调器准入激活或推理请求时才懒挂载。此前测试集对两条权重链路**零回归覆盖**：

| 链路 | 生产路径 | 既有测试覆盖 | 状态 |
|---|---|---|---|
| eager 反量化（GGUF Q8/Q4/F16 → float32） | `extractors.extract_gguf` → `dequantize`；`pretrained_inject_gguf.gguf_to_state_dict`；`extract_model_spec`（metadata 轻读） | `tests/` 内对 `inject_pretrained_weights / gguf_to_state_dict / extract_gguf / hf_to_state_dict` 引用 = 0 | ❌ 未覆盖 |
| 权重反序列化（safetensors / HF / pytorch 检查点） | `pretrained_inject.hf_to_state_dict`；`extractors.extract_pytorch`；装配缓存区域切片 `torch.load`（`whole_brain_standard_lang_mixin.py:166`） | 同上，0 引用 | ❌ 未覆盖 |
| 懒挂载守卫语义 | `_ensure_standard_language_loaded` pending/force-load 短路；`peek_whole_brain_trainer` 只读不触发构造 | 无隔离断言 | ❌ 未覆盖 |

核查确认的路径事实（非推测）：

- **GGUF 反量化**：`extractors.py:173-178` 非 F32 张量走 `gguf.dequantize(t.data, qtype)`，统一 `np.asarray(..., dtype=np.float32)`；F32 直取 `t.data`。`gguf_to_state_dict` 再 `torch.from_numpy(arr.copy())` 出 `torch.Tensor`。
- **HF/safetensors**：`hf_to_state_dict` → `extract_huggingface` 出 numpy → `torch.from_numpy`。
- **pytorch 检查点**：`extract_pytorch` 顶层遍历 `torch.load`，仅取 `detach()` 后为张量的顶层条目（**现状口径：嵌套 `model_state_dict` 字典不展开**，本专项不改该行为，只据实记录）。
- **装配缓存切片**：`lang_layer_assembly.pt.<region>.pt` 结构 `{region_fp, state, dtype}`；BF16 落盘，加载分支按 `dtype` 转 float32（`whole_brain_standard_lang_mixin.py:166-176`）。
- **懒挂载分支**：`whole_brain_standard_lang_mixin.py:80-90`，`lazy_mount=true` 且非 force-load → 置 `_std_lang_lazy_pending`、`_use_standard_language=False`、仅恢复 four_head 切片后早退；`_ensure_standard_language_loaded()` 未挂且非 pending 返回 `False`，已挂幂等返回 `True`。

## 二、改动（仅新增隔离回归测试，零生产代码/配置改动）

新增 `tests/common/L2_0_tools/seeds/test_weight_deserialize_paths.py`，9 例：

| # | 测试 | 覆盖路径 | 边界 |
|---|---|---|---|
| 1 | `test_extract_gguf_dequantizes_to_float32_numpy` | `extract_gguf` 反量化 → float32 numpy，键/形状/dtype 非空 | 本机 71MB 自有 Q8_0 切片，0.75s 级；不触 1.1GB 1.5B |
| 2 | `test_gguf_to_state_dict_emits_torch_tensors` | `gguf_to_state_dict` numpy→torch，张量 dtype/形状/量化格式/指纹 | 同上小切片 |
| 3 | `test_extract_model_spec_reads_metadata_without_full_dequant` | `extract_model_spec` 只读 metadata 出规格字段（`max_tensors=1`） | 只断言字段口径，不断言非零 |
| 4 | `test_hf_to_state_dict_roundtrip_synthetic_safetensors` | `hf_to_state_dict` safetensors 反序列化往返、数值 `allclose` | 本机无小体积真实 safetensors 种子；合成文件落盘回读，不联网拉权重 |
| 5 | `test_extract_pytorch_checkpoint_roundtrip` | `extract_pytorch` 检查点反序列化、float32 口径与数值 | 按现存顶层口径保存顶层张量键 |
| 6 | `test_assembly_cache_region_slice_roundtrip` | 缓存切片 `{region_fp,state,dtype}` 写盘→`torch.load` 回读，键/形状/BF16 不丢 | 合成临时切片，tmp 口径 |
| 7 | `test_assembly_cache_real_region_slice_reads_metadata_only` | 本机既有 four_head 缓存切片（~21MB）可 load、结构可读 | 只读结构，不 `load_state_dict`、不整模型装配 |
| 8 | `test_lazy_mount_guard_skips_full_assembly_without_force_load` | 懒挂载守卫：非 pending/未挂载 → `_ensure...` 返回 False、模型保持 None | 直接实例化 Mixin，不构造引擎/不触发 eager 全量反量化 |
| 9 | `test_peek_vs_get_singleton_semantics` | `peek_whole_brain_trainer` 空缓存返回 None、不写单例（P1038-R4） | 用未占用探测 key；不调 `get`（避免真实训练器构造） |

## 三、验证证据

| 项 | 结果 |
|---|---|
| `ast.parse` 语法校验 | ✅ |
| `pytest tests/common/L2_0_tools/seeds/test_weight_deserialize_paths.py -v` | ✅ **9 passed in 23.97s** |
| 隔离边界 | 未构造 `WholeBrainTrainer`/全脑引擎/orchestrator/assembler；未加载 1.5B 常驻模型；未启服务端口；CPU 环境变量 `TIANDAO_NO_GPU/NO_NPU` 置位 |
| 生产代码/配置 diff | 零改动（仅新增测试目录与本专项文档） |

## 四、残留与诚实边界

1. **未覆盖 eager 全量装配端到端**：本批只隔离验证反量化/反序列化链路与守卫语义；标准层在协调器准入激活/推理请求时的真实懒挂载（`_std_lang_lazy_force_load=True` 重入 `_init_standard_language_from_config`）未在测试中触发——那是分钟级、6GB 量级路径，留待生产态或专用 `--runslow` 探针，不在隔离基线内冒充已验。
2. **safetensors 用合成文件**：本机无小体积真实 HF 种子，链路口径由合成往返证明；真实第三方 GGUF/HF 种子的键名映射与架构适配（`adapt_state_dict_to_model`）未在本批断言。
3. **`extract_pytorch` 嵌套不展开是现状口径**：测试按现存顶层遍历行为编写；若未来要支持嵌套 `model_state_dict` 展开，属独立行为变更，需另立专项，不在本批顺手改。
4. **有效性不冒充**：本批证明"链路可走通、口径正确、守卫成立"（活着/结构贯穿），不证明反量化精度达标、不证明训练 loss 收敛或标准层推理有效（规则 L6：活着 ≠ 有效）。
5. **第三方边界**：GGUF 解析依赖 `gguf` 库；测试未触碰 `llama_cpp`/`faster_whisper` 等第三方运行时（对齐 P1052 第三方隔离口径）。

## 五、改动清单

- 新增 `tests/common/L2_0_tools/seeds/test_weight_deserialize_paths.py`（9 例隔离回归）
- 新增本专项文档 `docs/validation/P1054_lazy_build下权重反量化与反序列化路径隔离回归专项.md`
- 生产源码、配置、世代权重：零改动
