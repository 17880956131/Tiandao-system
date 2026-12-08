# P1056 视觉/多模态接线打通：vision_z 回流主循环与 serial_stages 装配活性取证

> **状态**：已完成（本线改动 + 小规模 CPU 推理验证；未做完整训练/收敛验证）
> **侧别**：混合侧（系统侧装配/配置接线 + 模型侧视觉编码链）
> **类型**：验证记录（含实际代码/配置改动，改动清单见第五节）
> **作者**：豆包 Doubao · 子智能体（任务 C 接线代理）
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见，诚实约束，不编造版本号）
> **复核**：未复核（本线自取证；结论与证据一一对应，未经过人工二次复核）
> **生成日期**：2026-12-01
> **工具来源**：豆包
> **编号核验（规则M）**：`scripts/allocate_p_number.py --next` = 1056；全仓检索 `P1056` 文档/引用为 0，无撞号。

---

## 一、任务范围与判定口径

### 1.1 被核实/修复对象

1. `UnifiedModalEncoder`（`src/common/L3_0_base/unified/modal/encoder.py`）是否被全脑实例化（装配）、被真实数据驱动（消费）、输出被下游真实消费（活着/有效）。
2. `SharedVisionBackbone`（`src/common/L4_1_models/vision/shared/backbone.py`）同上。
3. 端到端追踪数据流与字典 key：`vision_z` 产生点、主循环读取 `visual_features` 处、多模态命中 0 根因、`serial_stages` 为空根因。
4. 把视觉按 `vision_z` 配置化接回主循环，使 `serial_stages` 真实装配、真实数据流经下游，修复多模态命中 0。

### 1.2 判定口径（先验活、再验效；严格区分“在跑/有输出”与“在活/有效”）

- **注册**：组件是否在 `module_registry` 有条目；**编排**：是否进入训练装配清单；**接线**：是否有 `invoke` 输入/输出键契约；**装配**：是否被实例化进全脑可训练图；**消费**：是否被真实数据驱动；**活着**：输出是否被下游真实读取；**有效**：是否产生可回传/可度量的学习信号。
- 禁假红线：不使用 `randn`/启发式/占位/缓存回放冒充真实数据或学习产物；真实视觉数据来源限定 `data/datasets/apple/raw/images`（10 张 PNG）。
- 配置驱动：组件走 `module_registry`，配置走 `config_router.load_yaml_config()`，数据路径走 `path_canon.canonicalize()`；`src/` 内未新增 `@component` 装饰器。

## 二、根因定位（实测，非注释推断）

### 2.1 `serial_stages` 为空根因：引擎未展开 `_includes`

- 装配入口 `configs/model/cognitive/cognitive_matrix_assembly.yaml` 用 `_includes` 引用拆分文件；`serial_stages` 落在被包含的 `information_flow` 分片（`configs/model/cognitive/assembly/information_flow.yaml`，13 个阶段）。
- 旧 `UnifiedPipelineEngine._load_config()` 直接 `yaml.safe_load`，**不展开 `_includes`**：装配文件内嵌的 `information_flow` 段只有 `periodic_stages`，没有 `serial_stages`，故默认装配路径 `serial_stages=[]`。
- 实测复现：默认装配实例化后 `serial_stages` 计数 = **0**；直读 `information_flow.yaml` = **13**；经 `config_router.load_yaml_config()`（其聚合逻辑已处理 `_includes`/`_inherits`）合并后 = **13**。
- 同类空装配风险点：`system_orchestrator.py`、`cold_start.py`、`consciousness_injector.py` 等处用默认装配路径构造引擎，均受同一根因影响。

### 2.2 多模态命中 0 根因：键契约错配 + 真实像素帧未进批次

- 下游 `WholeBrainAE.forward()` 读取的真实契约键是 **`vision_z`**（`src/common/L4_1_models/integrations/whole_brain_ae.py:192`），不读 `visual_features`。
- 生产侧 P731 先产出 `visual_features`(128D)，P767 再由 `generative_vision_encoder` 或 `visual_features[:64]` 派生 `vision_z`(64D)；当批次无真实帧、GVE 未装配时，`vision_z` 落到缓存/`randn_fallback`。
- 数据集批次构造器 `_build_dataset_batch()` 原先把 `images` 硬置为 `None`：`data/datasets/apple/raw/images` 的 10 张真实像素帧从未进入主循环，因此 `visual_features` 无真实来源，下游 `vision_z` 分支拿不到真实输入 → 真实命中 0。
- `generative_vision_encoder` **不在** `module_registry` 分片内（仅出现在 `unified_training.yaml` 装配清单）；P767 查 `engine._trainable_components` 取不到，走 `visual_features` 兜底链。

## 三、修复前后关键命中计数

> 计数口径：同一探针/同一真实数据集，修复前（改动前工作区行为）与修复后（本次改动后）对照。

| 指标 | 修复前 | 修复后 | 证据 |
|---|---|---|---|
| 默认装配 `serial_stages` 计数 | 0 | 13 | 引擎实例化后 `_flow_config["serial_stages"]` 长度 |
| `information_flow` 路径 `serial_stages` 计数 | 13 | 13 | 同上（对账一致） |
| 数据集批次 `images` 装载 | `None`（硬置空） | `(2, 3, 64, 64)` float32 | `_build_dataset_batch()` 返回批次 |
| 真实像素非零判定（std>1e-6） | 无帧可判 | 命中（std=0.1601） | 像素 min 0.1961 / max 0.5922 / mean 0.3941 |
| `visual_features` 生产 | 无真实来源 | `(1,128)`，norm=0.6715 | `UnifiedMultimodalEncoder.encode_vision` |
| `vision_z` 生产 | 仅缓存/randn 兜底 | `(1,64)`，finite=True | `visual_features[:, :64]` |
| 下游 WholeBrainAE `vision` 分支命中（无 `vision_z`） | 0（zs keys=[]） | 0（对照基线，保持） | `ae.forward({})` |
| 下游 WholeBrainAE `vision` 分支命中（真实 `vision_z`） | 0 | **1**（zs keys=`['vision']`，vision_mse=0.356672） | `ae.forward({"vision_z": vision_z})` |

## 四、真实数据驱动证据

- **来源路径**：`data/datasets/apple/raw/images`（规则指定真实视觉数据目录）。
- **张数**：raw/images = **10** 张 PNG（`apple_image_0000.png` … `apple_image_0009.png`）；`processed/images` 同为 10 张。
- **真实性判据**：批次帧像素 std=0.1601（非全零、非零向量）；未与 `randn` 分布做启发式比对；特征文件 `processed/features/*.json` 仅为颜色/成熟度/形状统计，**未**被当作编码器输出使用。
- **链路**：真实 PNG → PIL 缩放 64×64 → CHW float32[0,1] → `encode_vision` → `visual_features(128)` → `vision_z(64)` → `WholeBrainAE` 编码/重建分支。
- **内存约束**：仅小规模 CPU 前向（batch=2，64×64），未触发完整训练/反向传播；探针运行前 `TEMP/TMP` 重定向到仓库 `tmp/pytmp`。

## 五、本次改动文件（绝对路径）

| # | 文件绝对路径 | 改动内容 |
|---|---|---|
| 1 | `C:\Users\17880\Desktop\Tiandao-system\src\common\L4_0_engines\pipelines\unified_pipeline_engine.py` | 新增 `_read_merged_yaml()`：经 `config_router` 聚合展开 `_includes`/`_inherits`（复用 `_deep_merge`），`_load_config` 改用它；聚合失败 L8 回退原始未展开字典。修复默认装配 `serial_stages=[]`。 |
| 2 | `C:\Users\17880\Desktop\Tiandao-system\configs\services\training\unified\unified_training.yaml` | `dataset_train` 下新增 `vision_images` 配置段（`enabled/dir/size/id_prefix`），目录指向 `data/datasets/apple/raw/images`；零硬编码路径进 `src/`。 |
| 3 | `C:\Users\17880\Desktop\Tiandao-system\src\systems\whole_brain_system\L5_1_system\serve_train_coordinator_dataset_mixin.py` | 新增 `_dataset_vision_cfg()`/`_dataset_image_map()`/`_load_dataset_image()`；按 `image_id` 配对真实图片（缺配时序号轮转真实清单），装入 `batch["images"]` 与 `images_source="dataset_real"`；一张真实帧都未加载时 `images=None`（禁假降级）。路径经 `path_canon.canonicalize()`。 |
| 4 | `C:\Users\17880\Desktop\Tiandao-system\src\common\L5_1_system\training_step_mixin.py` | P726/P731 编码链 admitting 预设的 `dataset_real` 真实帧：`batch["images"]` 已由数据集装入时，不被屏幕采集间隔门控拦截，直接进入既有 `encode_vision` 路径；无预设帧时维持原离屏/预编码/屏幕采集路径不变。 |
| 5 | `C:\Users\17880\Desktop\Tiandao-system\tests\test_vision_wiring_taskC.py` | 新增正式目标测试（3 例）：serial_stages 双路非空、数据集批次真实帧非零、真实 `vision_z` 命中 WholeBrainAE vision 分支。路径由 `Path(__file__).resolve().parents[N]` 推导，无绝对路径硬编码。 |

> 说明：工作区为多执行线共享脏工作区，`git diff` 中上述文件还包含其他执行线在途改动；本线只上表所列 hunk，未触碰协作边界文件（`launch_gate.yaml`、`health_inspector.yaml`、`start.py`、`start_api_only.py`、`url_map_snapshot.py`、`health_inspector.py` 及其测试）。

## 六、七层链状态核实（`UnifiedModalEncoder` / `SharedVisionBackbone`）

| 层 | `SharedVisionBackbone` | `UnifiedModalEncoder` | 实测依据 |
|---|---|---|---|
| 注册 | 有条目（`099b_common_L4_1_models_vision.yaml`，brain_region=vision，status=`pending_owner`，auto_registered=true） | 有条目（`095_common_L3_0_base_unified.yaml`，brain_region=association，status=`infra_sink`，auto_registered=true） | 注册表分片直读 |
| 编排 | 列入 `unified_training.yaml` 装配清单（enabled） | **未**进入训练装配清单 | 装配清单扫描 |
| 接线 | `invoke={}`，无输入/输出键契约；无 `default_config/params` | `invoke={}`，无契约；无 `default_config/params` | 注册表 `ComponentInfo` |
| 装配 | **未装配**：`declaration_only=True`（声明桩），预加载跳过；P731 生产侧实例化的是 `UnifiedMultimodalEncoder`（integrations），非本类 | **未装配**：`declaration_only=True`，无调用方实例化 | 注册表桩判定 + `src/` 引用扫描 |
| 消费 | 未被真实数据驱动 | 未被真实数据驱动 | 同上 |
| 活着 | 输出未被下游读取 | 输出未被下游读取 | 同上 |
| 有效 | 无学习信号证据 | 无学习信号证据 | 本线未做反向/梯度验证 |

**结论（事实）**：这两个类当前停留在“注册-声明桩”层，未进入装配/消费/活着/有效层。`src/` 内除自身模块、`__init__` 懒加载导出与子类 `OmniModalEncoder` 外，无全脑装配引用。按规则 V4（不强制错配消费者），本线未为它们硬造下游消费；其接入属后续缺口（见第七节）。

**本次真正在活的视觉链**：`UnifiedMultimodalEncoder`（integrations，视觉骨干 `VisionEncoderVisual`）→ `visual_features(128)` → `vision_z(64)` → `WholeBrainAE`。该链已用 10 张真实苹果图完成前向命中验证。

## 七、门禁与测试结果

| 门禁 | 结果 |
|---|---|
| `py_compile`（改动 3 个 `.py`） | 通过（exit=0；pyc 缓存重定向到 `tmp/pytmp/pyc`） |
| `ruff check .`（全仓） | **All checks passed!** |
| `ruff format --line-length 120`（仅本次改动文件） | 已格式化，复查 `ruff check` 通过 |
| `scripts/detect_wiring_conflicts.py --strict` | CRITICAL=0，WARNING=0，INFO=1（懒加载膨胀，基线既有），✅ 未检测到严重冲突 |
| `scripts/architecture_audit.py` | 改动后 ERROR=32 / WARNING=82，与改动前基线（32/82）持平，**无新增 WARNING**；GATE verdict=pass，critical=0 |
| `tests/test_smoke.py` | 709 passed，2 failed |
| `tests/test_models_unified.py` | 3 passed，9 skipped（环境/权重守卫跳过） |
| `tests/test_vision_wiring_taskC.py`（本线新增） | **3 passed** |

### 7.1 smoke 2 例失败的性质判定（非本线引入）

- 失败用例：`test_yaml_syntax[...configs/module_config.yaml]`、`test_config_linkage`。
- 报错：`[Errno 13] Permission denied: '...configs/module_config.yaml'`。
- 实测：`configs/module_config.yaml` 在文件系统上是一个**未跟踪的空目录**（非文件，今日 17:23 由其他执行线产生），YAML 遍历器把目录当文件读取触发 IsADirectory/Permission 错误。本线未创建、未改动该目录；属环境/在途制品问题，建议由对应执行线清理，本线按协作边界不删除他人制品。

## 八、剩余缺口与风险（诚实清单）

1. **两个声明桩未接入**：`SharedVisionBackbone`、`UnifiedModalEncoder` 仍为 `declaration_only`，无 `invoke` 契约、未装配、无下游消费。要真正入链，需先在 `module_registry` 补 `default_config` 与输入/输出键契约，并在装配清单与真实消费者两端对齐维度，禁止只挂命名不接数据。
2. **GVE 未注册**：`generative_vision_encoder` 不在 `module_registry`；当前 `vision_z` 走 `visual_features[:64]` 兜底，未经生成式视觉编码器。
3. **仅前向验证，未验有效**：本线只做小规模 CPU 前向命中，未跑反向传播/梯度覆盖率/收敛；视觉分支是否真正学到重建，需后续在内存红线内补组件级训练验证。
4. **配对轮转**：特征 `json` 缺 `image_id` 时，图片按序号在真实清单内轮转，存在文本-图片非严格配对；后续应补齐 `image_id` 一一对应。
5. **数据集批次到主循环的端到端时序**：本线在 Mixin 批次构造与 P731 入口两处接通；完整协调器→引擎长链的跨步真实帧复用（缓存/历史去坍缩）沿用既有 P770/P720 机制，未在本线做长程时序压测。
6. **环境遗留**：`configs/module_config.yaml` 空目录需对应执行线清理后，smoke 全量 YAML 语法检查方可转绿。

## 九、溯源与复现说明

- 配置读取：`common.L3_0_base.config.config_router.load_yaml_config`；路径规范化：`common.L5_0_core.path_canon.path_canon.canonicalize`。
- 临时探针（`tmp/taskC_*.py`、`tmp/taskC_debug.py`、`tmp/taskC_audit_after.log`）为过程证据，按规则用完即删；正式可回归验证以 `tests/test_vision_wiring_taskC.py` 为准。
- 复现命令（仓库根，venv 解释器）：
  - `python -m pytest tests/test_vision_wiring_taskC.py -q`
  - `python scripts/detect_wiring_conflicts.py --strict`
  - `python scripts/architecture_audit.py`
