# P294-补 自适应循环 Transformer 加载效率量化验证

> ⚠️ **历史文档标记**
> 本文档为历史验证记录，其中描述的`data/seeds/`目录结构已失效。
> 当前模型文件已统一存储在`data/models/`下，GGUF模型在`data/models/gguf/`。
> 详见 [DOCUMENT_STATUS.md](../DOCUMENT_STATUS.md) 和 [P311_数据目录治理专项方案.md](P311_数据目录治理专项方案.md)。


| 项 | 内容 |
|---|---|
| 编号 | P294-补 |
| 类型 | 量化验证（补强 P294 结论，回答「循环维度/层数时加载效率如何」）|
| 触发 | 用户「通过自适应循环Transformer，即标准层和四头层，循环他们的维度和层数的时候，就是加载的效率如何」→「好的，执行吧」|
| 方法 | 合成 `model_spec` 实例化 `SelfAssemblingModel`（标准模式 / 四头层模式），实测参数量、等效深度、前向遍历次数、扩展行为；再用真实映射函数 `_preprocess_external_state_dict` / `_adapt_weight_to_shape` 量化注入命中 |
| 脚本 | `scripts/verify_loop_loading_efficiency.py` |
| 结果 | **PASS=22  FAIL=0** |
| 结论 | 循环只扩「等效深度（遍历次数）」，不扩「参数量/加载量」；标准模式强制 1× 遍历，第三方权重 1× 注入即全效；真正破坏加载成果的是层数填充与维度重建 |

---

## 一、实测环境与配置

| 项 | 值 |
|---|---|
| 平台 | Windows / `.venv`（torch 2.13.0+xpu），CPU |
| 规格 | `d_model=256`、`n_heads=4`、`n_layers=6`、`vocab=2048`、`feed_forward_length=1024` |
| 标准模式 spec | `attention_type=standard`、`arch_family=qwen`、`source=qwen2.5` |
| 四头层模式 spec | 无架构字段（`_use_standard_attention=False`）|

> 说明（2026-09-14 勘误）：本机 `data/seeds/` **实际存在 9 个真实 `.gguf` 种子**（约 6.65 GB），
> 且已由 `data/reports/seed_models_verify_report.json` 校验通过（`total:9 / passed:9`）。
> 之前"仅有 `provenance/provenance_db.json`、无任何 `.gguf`"的判断有误——根因是
> `.gitignore:89:data/seeds/`（连同 `.gitignore:85 *.gguf`、`88 data/weights/` 等）
> 将整个目录排除，目录/版本列举只反映被跟踪文件，故只看到 `provenance/provenance_db.json`。
> 文件并未丢失（`git ls-files data/seeds` 仅跟踪 `provenance/provenance_db.json` 即为此故）。
>
> 本验证仍采用（a）真实模型实例化量参数 /（b）真实映射函数喂合成 state_dict 量注入命中
> 两条互补路径，二者均为生产代码真路径，非推演——原因是本轮问题是"循环维度/层数时的加载效率"
> （参数量与加载量核算），与 GGUF 具体反量化无关；真实 GGUF 端到端反量化注入
> 已另行完成，见 `docs/validation/P294补2_真实GGUF种子端到端反量化注入验证.md`
> （PASS=19/FAIL=0，真反量化 290 张量、覆盖 278 个模型参数）。

## 二、参数构成与循环开销（V1-V3）

以标准模式为例：

| 指标 | 数值 |
|---|---|
| `total_params` | 8,348,339 |
| `core_encoder`（6 层）参数 | 5,904,384（占总量 **70.73%**）|
| 循环机制参数（`loop_gate`+`loop_controller`+`loop_position_encoding`+`loop_norm`）| 109,697（占 core 的 **1.858%**）|

**V2 循环权重共享**：`num_loops 4 → 8`，参数量 `8,348,339 → 8,348,339`，**delta=0**。
即加载量恒为 `O(n_layers)`，与循环次数**完全解耦**；循环次数只改前向遍历轮数。

**V3 等效深度**：`n_layers × num_loops = 6 × 8 = 48`（循环前 6×4=24）。

## 三、前向遍历次数：加载语义（V4）

| 模式 | 遍历层体次数 | = n_layers × | 说明 |
|---|---|---|---|
| 标准模式 | **6** | 1× | [P228-opt10] 强制 `current_num_loops=1`，忽略 `num_loops=8` |
| 四头层模式 | **24** | num_loops(4)× | 权重被重复跑 4 遍 + 叠加循环位置编码 |

标准模式把所有第三方权重「跑一遍就跑完」，是第三方权重**不失真生效**的关键；
四头层模式若承载第三方权重，会被重复遍历并叠加随机循环 PE，破坏权重语义。

## 四、运行时扩展行为（V5-V6）

| 扩展 | 标准模式（ModuleDict 层）| StandardTransformerBlock 层 |
|---|---|---|
| `expand_layers(+2)` | **拒绝**：`legacy ModuleDict layers not supported`，参数不变 | 新增 2 层随机初始化，参数 **+1,968,128** |

- `expand_dimensions(256→512)`：仅追加 `dim_adapter = Linear(256,512,bias=False)`，参数 **+131,072**，
  `d_model` 仍为 256（层/embedding 未重建）。
- 含义：真扩维需 `rebuild_with_new_dim()`，会重建 embedding/core_encoder/lm_head →
  **已加载的第三方权重清零**；当前 `expand_dimensions` 只挂投影层，旧权重信息保留。

## 五、层数比例映射（V7）

`_preprocess_external_state_dict(state_dict, target_n_layers=N)` 的层号映射 `dst = round(i/src_max*(N-1))`：

| 场景 | 结果 |
|---|---|
| 源 24 层 → 目标 6 层 | 目标层 `[0,1,2,3,4,5]` **全被覆盖**；各目标层源数 `[3,4,5,5,4,3]` → **每层均为多源均值融合（稀释，无单源保真）** |
| 源 4 层 → 目标 6 层 | 仅覆盖 `[0,2,3,5]`，**缺层 `[1,4]`** → 后续 `_fill_breakpoints` 最近邻复制补齐（**无新知识**）|

即：源层多于目标层 → 信息被平均稀释；源层少于目标层 → 缺层靠复制填充。

## 六、形状适配命中（V8）

`_adapt_weight_to_shape` 行为实测（全部命中）：

| 场景 | 行为 | 结果 |
|---|---|---|
| 形状匹配 | 原样 | ✅ (32,64) |
| 列多 | SVD 截断降维 | ✅ (32,128)→(32,64) |
| 列少 | 零填充升维 | ✅ (32,32)→(32,64)，补零列=0 |
| 行多 | 均匀采样 | ✅ (128,32)→(64,32) |
| 行少 | 重复填充 | ✅ (16,32)→(64,32) |
| 1D 截断 | 取前 N | ✅ (64,)→(32,) |
| 无法适配 | 返回 None（静默跳过）| ✅ |

## 七、结论

1. **循环省的是参数与加载量**：`num_loops` 只影响等效深度/前向遍历次数，加载量恒为 `O(n_layers)`，
   循环机制参数仅 `1.858%`。
2. **标准模式 1× 遍历**：第三方标准权重注入后只跑一遍，不被循环重复与随机 PE 干扰。
3. **真正会破坏加载成果的两件事**：
   - **层数**：源多→多源均值稀释；源少→`_fill_breakpoints` 复制填充（无新知识）。
   - **维度**：真实 `rebuild_with_new_dim()` 会重建层并清零已加载权重（`expand_dimensions` 仅挂投影适配）。
4. `_adapt_weight_to_shape` 的 SVD 降列 / 零填充升列 / 行采样 / 行重复都是**有损**适配；
   无法适配则静默 `None` 跳过（命中率隐患）。

## 八、复现

```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python.exe scripts\verify_loop_loading_efficiency.py
```

预期输出末行：`结果: PASS=22  FAIL=0`。
