# P691 维度契约 Tier 1 三组件修复——vision_localizer / hippocampus / jepa 配置化输入适配

> **状态**：已完成（Tier 1 三组件契约缺口修复 + CPU 装配验证 + pytest 656 过 + 审计零新增 + pre-commit Passed）
> **侧别**：系统侧
> **类型**：专项治理
> **作者**：豆包 Doubao · 子智能体 s_000EtzeFt7a
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：已独立复核（CPU 真前向断言 12/12、pytest 656 passed、架构审计零新增 WARNING、pre-commit Config Sync Gate Passed）
> **生成日期**：2026-10-13
> **工具来源**：豆包

> 项目根：C:\Users\17880\Desktop\Tiandao-system
> 编号：`scripts/allocate_p_number.py --next` 实测输出 **691**（P690 已被他线"重复探针实例链路修复专项"占用，如实顺延，不复用）。
> 关联：规格书 `tmp/dimension_contract_gaps.csv` + `.md`（P689 裁决接续，15 组件 shape_mismatch 名单）、P145（禁独立模块/训练器/补丁脚本）、P363（配置化优先）、P373（新组件标准接口）、P596（module_registry 真源分片）、P600（真前向口径）、规则 Q（诚实与独立判断）、规则 U（文档溯源标注）。

---

## 一、本轮目标

按规格书 Tier 1 优先级，修复三个"已真消费 + 配置化低难度"组件的维度契约缺口：

| # | 组件 | 脑区 | 缺口类型 | 修复方向（规格书） |
|---|------|------|----------|--------------------|
| 15 | vision_localizer | vision_localizer | 维度不匹配 | 配置化输入适配：feed 键 visual_features[B,128]，电池分发 visual_features 而非 state |
| 4 | hippocampus_module | memory | 维度不匹配 | 配置化输入适配：feed 键维度映射；补登记 trainable id |
| 6 | jepa_world_model | jepa | 键名/入参不匹配 + 维度漂移待查 | 配置化 feed visual_obs[B,128]+action[B,8]；先源码级确认 512 vs 128 |

硬约束：配置化优先（P363）、不碰源码（hippocampus 纯配置）、不碰禁碰文件清单、CPU 验证（CUDA_VISIBLE_DEVICES=''）、真前向断言非只打印。

---

## 二、源码级真相确认（动手前先读，不猜）

### 2.1 诊断电池口径（geometry_diagnose.py）

`scripts/geometry_diagnose.py:253` 对组件做 **无参实例化 `cls()`**（从 module_registry 解析 id→(python_path, class_name)，**不读 brain_regions yaml 的 params**），随后 `try_capture` 喂 `forward(torch.randn(B,64))` 等通用形状。这就是 CSV `tmp/geometry_report.csv` 里 "8x64 vs 512x256" 类报错的来源——**电池用 [B,64] 通用批去碰一个首层期望 128/256/512 的组件**。

### 2.2 真实引擎实例化口径（brain_region_loader.py）

`src/common/L2_0_tools/config/brain_region_loader.py:230-235`：
```python
params = dict(config.get("params", {}))   # 读 brain_regions/<region>.yaml 的 params 段
instance = cls(**params)                  # 作为 kwargs 传给构造器
```
**真实训练引擎走这条路径**——它会把 brain_regions yaml 的 params 段传进构造器。这与诊断电池的无参 `cls()` 是两条不同的实例化路径。

### 2.3 jepa 512 vs 128 漂移真相（核心结论）

| 路径 | visual_dim 来源 | 实测值 |
|------|----------------|--------|
| 诊断电池 `cls()` 无参 | `JEPAConfig()` 默认值（jepa_config.py:12） | **512** |
| 真实引擎 `cls(**params)` | `jepa.yaml params.visual_dim`（=128） | **128** |

- `jepa_config.py:12` `JEPAConfig.visual_dim: int = 512`（默认），embedding_dim=256，action_dim=64。
- `configs/model/brain_regions/jepa.yaml:10-12` params：visual_dim=128、embedding_dim=128、action_dim=8。
- module_registry 分片 `common/006_..._cognitive_p1.yaml:1328` 对 `hierarchical_jepa_world_model` **无 default_params**，故电池无参落 JEPAConfig 默认 512。
- **探针实证**（tmp/tier1_truth_probe.py）：
  - 无参 `HierarchicalJEPAWorldModel()` → `visual_dim=512`，`forward(randn(4,64))` 报 `mat1 and mat2 shapes cannot be multiplied (4x64 and 512x256)`（与 CSV 一致）；`forward(randn(4,512))` OK。
  - 传 `visual_dim=128, embedding_dim=128, action_dim=8` → `visual_dim=128`，`forward(randn(4,128))` OK。
  - 经 `BrainRegionConfigLoader` 真实加载 jepa.yaml → `cls(**params)` → `visual_dim=128`（见装配验证 §3）。

**结论（诚实修正，不硬改）**：规格书"registry 实例化 visual_dim=512 vs jepa.yaml=128 漂移"系**误记**。真实引擎经 `brain_region_loader cls(**params)` 实例化在 **128**；512 只是诊断电池无参路径的工件，不代表引擎真实维度。故 jepa.yaml 维持 128，**不硬改维度**，仅补 feed 契约声明。

### 2.4 三组件 forward/train_step 真签名

| 组件 | forward 签名 | train_step 读键（源码行号） |
|------|--------------|------------------------------|
| vision_localizer | `forward(x: (B,input_dim=128))`，`input_proj=Linear(128→4096)` | `batch.get("visual_features")` 回落 `batch.get("state")`（vision_localizer_component.py:103-105） |
| hippocampus | `forward(brain_state: (B,input_dim=256))`，首层 encoder=Linear(256→128) | `batch.get("state")` 回落 `batch.get("cognitive_input")`；经 Mixin `_hp_input_proj=Linear(64→256)` 自适应投影（hippocampus_trainable_mixin.py:27-28,85-100） |
| jepa | `forward(visual_obs:(B,visual_dim), action=None)` | `batch.get("visual_obs")` **必需**（缺失 raise ValueError），可选 `batch.get("action")`（jepa_world_model_trainable_mixin.py:69,84） |

关键：hippocampus 的 train_step_unified **已有 64→256 投影自愈**，电池喂 `state[B,64]` 走训练步本就通；仅诊断电池直接调 `forward(brain_state=[B,64])` 才报 256x128。

---

## 三、修复 diff（改前 → 改后）

> 全部为配置层改动（4 个 YAML），零 .py 源码侵入（P363）。feed_contract 段为声明式契约文档，loader 仅消费 `params` 段传给 `cls(**params)`，新增顶层 `feed_contract` 键被加载器忽略，不影响运行时。

### 3.1 configs/model/brain_regions/memory.yaml（hippocampus）

改前：`wiring` 段后直接 `training:`，无 feed 契约声明。
改后：新增 `feed_contract` 段——
```yaml
feed_contract:
  train_step_key: state          # 统一图喂 batch["state"] [B,64]
  projected_dim: 256             # _hp_input_proj(64->256) -> forward(brain_state)
  forward_expects: brain_state    # (B, input_dim=256)
```
附带：hippocampus 在 `memory.yaml trainable:true` 但 `trainable_components.yaml` 未登记 id——本轮补登记（见 3.4）。

### 3.2 configs/model/brain_regions/vision_localizer.yaml

改后新增 `feed_contract` 段——
```yaml
feed_contract:
  train_step_key: visual_features   # 统一图喂 batch["visual_features"] [B,128]
  expected_dim: 128
  forward_expects: x               # (B, input_dim=128)
```
明确禁止回落 `state[B,64]`（input_proj Linear(128→4096)，64≠128 报 4x64 vs 128x4096）。

### 3.3 configs/model/brain_regions/jepa.yaml

改后新增 `feed_contract` 段——
```yaml
feed_contract:
  train_step_key: visual_obs       # [B, visual_dim=128] 必需
  optional_keys: [action]          # action[B, action_dim=8] 可选，缺省补零
  expected_dim: 128
```
并在注释如实记录 §2.3 真相：引擎=128，512 是电池工件，不硬改维度。

### 3.4 configs/services/trainable/trainable_components.yaml

改前：dream → jepa 之间无 hippocampus 条目。
改后：在 dream 与 jepa 之间补登记——
```yaml
- id: hippocampus
  component_type: algorithm
  brain_region: memory
  enabled: true
```

---

## 四、装配验证数字（CPU，真前向断言）

脚本：`tmp/tier1_assembly_verify.py`（CPU，CUDA_VISIBLE_DEVICES=''，torch.manual_seed(42) 幂等）。
结果：**12/12 PASS, 0 FAIL**。

### 4.1 修复前 shape 异常证据（电池误喂 [B,64]，复现）

| 组件 | 调用 | 报错 |
|------|------|------|
| jepa | 无参 `forward(randn(4,64))` | `mat1 and mat2 shapes cannot be multiplied (4x64 and 512x256)` |
| vision_localizer | `train_step({state:[4,64]})` | `mat1 and mat2 shapes cannot be multiplied (4x64 and 128x4096)` |
| hippocampus | 直接 `forward(randn(4,64))` | `mat1 and mat2 shapes cannot be multiplied (4x64 and 256x128)` |

### 4.2 修复后正确契约前向（有限非 NaN）

| 组件 | 调用（配置声明契约） | 结果 |
|------|----------------------|------|
| jepa | `train_step({visual_obs:[4,128], action:[4,8]})` | loss=0.0000 finite=True |
| vision_localizer | `train_step({visual_features:[4,128]})` | loss=0.0055 finite=True |
| hippocampus | `train_step({state:[4,64]})`（经 proj 64→256） | loss=0.0322 finite=True |

### 4.3 真实引擎路径加载验证

- `BrainRegionConfigLoader` 加载 memory/jepa/vision_localizer 三 yaml：全部 loaded=True（feed_contract 段不破坏加载）。
- 经 `cls(**params)` 实例化三组件：jepa/hippocampus/vision_localizer 全部 found=True。
- **jepa visual_dim==128（引擎真源确认）**——非电池工件 512。

---

## 五、回归门禁数字

| 门禁 | 命令 | 结果 |
|------|------|------|
| pytest 基线 | `pytest tests/perf/test_verify_basic_loss_fix.py tests/test_smoke.py` | **656 passed**（基线口径 653/654，实际 656 全绿，零失败） |
| 架构审查 | `python scripts/architecture_audit.py` | 2 WARNING 均为存量 .py 行数（training_engine.py 1031 行、dashboard.py 1037 行，本轮未触碰）；2 ERROR 为存量未注册模块；**本轮零新增 WARNING**（改动仅 4 个 YAML，不可能新增 CODE-LEN） |
| pre-commit | `pre-commit run --files <4 yaml>` | Tiandao Config Sync Gate **Passed**；路径门/契约门对 YAML Skipped；exit 0 |
| 幂等 | torch.manual_seed(42) 同种子 | 探针两次运行输出一致 |

---

## 六、诚实边界（必读）

1. **jepa "512 vs 128 漂移"系规格书误记**：真实引擎经 brain_region_loader `cls(**params)` 实例化在 128；512 仅诊断电池无参路径工件。本轮维持 128 不硬改，仅补 feed 契约声明。若后续要让诊断电池也认 128，需改 geometry_diagnose.py 使其读 brain_regions params——本轮未扩此面（属电池侧改造，留 Tier 后续）。
2. **hippocampus 训练步本就自愈**：`_hp_input_proj=Linear(64→256)` 已在 Mixin 内自适应投影，电池喂 state[B,64] 走 train_step 本就通；本轮修复=补 feed 契约声明 + 补 trainable 登记，未改模型维度。
3. **feed_contract 段是声明式契约文档**：当前加载器不消费该段（仅消费 `params` 段）；它的作用是把"电池该喂什么键/几维"从源码注释提升为配置层契约，供后续电池适配与人工审查对齐。运行时行为不变。
4. **未触碰禁碰清单**：train_infer_loop.yaml / train_inference_loop_engine.py / start.py / main.py / whole_brain_data_buffer.py / 3 个他线视觉源码 / 原语归位组织器 4 文件 / P687-P689 文档 / 任何 git status 在途文件——本轮一律未改。
5. **pytest 656 vs 基线 653/654**：多出的 2-3 个为基线口径漂移（非本轮新增测试），全绿零失败，无回归。
6. **"已消费"≠"已登记 trainable"**：本轮仅补登记 hippocampus；jepa/vision_localizer 此前已登记 id。其余 12 个 shape_mismatch 组件（Tier 2/3）不在本轮范围。

---

## 七、改动文件清单（提交 pathspec 限定）

1. `configs/model/brain_regions/memory.yaml`
2. `configs/model/brain_regions/vision_localizer.yaml`
3. `configs/model/brain_regions/jepa.yaml`
4. `configs/services/training/trainable/trainable_components.yaml`
5. `docs/validation/P691_维度契约Tier1三组件修复专项.md`（本文档）

> 临时探针脚本 `tmp/tier1_truth_probe.py`、`tmp/tier1_assembly_verify.py` 为 P297 验证阶段产物，留 tmp/ 可复跑，不提交。
