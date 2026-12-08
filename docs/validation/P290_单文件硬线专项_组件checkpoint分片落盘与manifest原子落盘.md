# P290 单文件硬线专项：组件 checkpoint 分片落盘 + manifest 原子落盘

> 日期：2026-09-14 | 状态：**已落地并验证** | 关联：P267（组件 int8 压缩与续训）、P263（双速间隔 / checkpoint 间隔）、既有单文件硬线（`cleansing.yaml` / `brain_assembler.yaml` / `ModelingCheckpointMgr`）

## 一、起因

WPS 云盘同步 `桌面\Tiandao-system`，其**单文件上传上限 2 GB**：`data/checkpoints/whole_brain_joint/`
下的 `components_30.pt`（6304 MB）、`components_20_q8.pt`（2683 MB）被标记
「⚠ 超 2 GB，无法上传」——属**静默失败**，云端备份实际已中断。

排查结论：

1. `data/checkpoints/` 已在 `.gitignore:127` 排除，**git 不是问题**；问题在于**单个 `.pt` 文件本身过大**。
2. 项目早已存在「单文件 ≤500 MB」条文级硬线：`configs/cleansing.yaml`
   （`split_threshold_mb` / `weight_max_mb: 500`）、`configs/brain_assembler.yaml`
   （`heavy_mb_threshold: 2048`）、`brain_train_chain.save_checkpoint`（按组件分片）、
   `ModelingCheckpointMgr(max_shard_mb=500)`。
3. `scripts/whole_brain_train.py::_save_components_ckpt` 是**唯一**仍在写**整脑大单文件**的生产者
   （`components_<step>.pt` 一次性 `torch.save` 全部组件），是全链路最后一个不合规落盘点。

## 二、方案

三层改造，**config 驱动、零硬编码数值**；落盘异常一律 L8 降级，不阻断训练。

### 2.1 L1 生产侧：目录式分片布局

```
data/checkpoints/whole_brain_joint/step_<N>/
  ├── manifest.json                    # 原子落盘（最后写）
  ├── component_<idx>_<name>.pt        # 每组件一片（≤ max_shard_mb）
  │       └── 超限 → component_<idx>_<name>__part{NNN}.pt   （沿 dim0 二级切分）
  └── optimizer.pt                     # 优化器状态独立成片
          └── 超限 → optimizer__part{NNN}.bin              （序列化字节级切分）
```

`manifest.json` 最后写入（先写全部 payload 再写清单），保证目录「要么完整、要么不存在」。

### 2.2 L1 分片引擎（`tensor_shard.py`，新增）

导出 `bytes_of / safe_name / save_tensor_dict / load_tensor_dict / save_object / load_object / dir_max_file_mb`。

- 张量 / 张量字典：超过 `max_mb` 时沿 **dim0** 分块，回载 `torch.cat(..., dim=0)`；int8 量化条目
  （`{q, scale, dtype, shape}`）同样可切。
- 任意可 pickle 对象（如嵌套的 `optimizer.state_dict()`）：按**序列化字节**切成 `.bin` 分片，
  以 `byte_split: True` 标记。
- 关键陷阱：`t[s:e]` 是原张量 storage 的**视图**，直接 `torch.save` 会把整块 storage 一并序列化
  （分片失效）→ 必须 `t[s:e].detach().clone()`。

### 2.3 L1 落盘 / 回载改造（`whole_brain_train.py`）

- `_write_shards()`：逐组件落片 → 记录每个文件尺寸 → **manifest 最后写**。
- `_read_ckpt()`：目录 + `manifest.json` → 逐组件回载（缺件 L8 记 `failed` 不抛）；单文件 → 旧路径 `torch.load`。
- `_resolve_ckpt()`：`--resume` 三形态自动识别（分片目录 / 根目录取最高 `step_<N>` / 旧单文件）。

### 2.4 L2 落盘闸门

每个分片落盘后 `os.path.getsize` 复核；`dir_max_file_mb()` 扫描目录**全部**文件；
超 `max_shard_mb` → manifest 记 `ok_size_under_shard_mb: false` 并告警（存在不可切分对象时）。

### 2.5 L3 config 驱动

`configs/unified_training.yaml::checkpoint_governance`：

```yaml
max_shard_mb: 500
cloud_safe_mb: 2048
```

消费端 `_read_ckpt_limits()` 读取本段；缺配置回退默认 `500 / 2048`（L8）。

## 三、验证结果

### 3.1 单元测试

```
.venv\Scripts\python.exe -m pytest tests/test_p290_ckpt_shard.py -q
..........                                                               [100%]
10 passed in 5.02s
```

覆盖：单文件预算、张量强制二级切分回载、int8 条目切分回载、任意对象字节切分回载、
目录全文件尺寸扫描、save/load 往返、尺寸闸门、`_resolve_ckpt` 取最高 step、config 阈值消费，
以及**回归围栏**（源码不得再出现 `components_{step}` 整脑单文件写入路径）。

### 3.2 端到端落盘 smoke（真实全脑）

```
.venv\Scripts\python.exe scripts\whole_brain_train.py --steps 20 --save --seed 42
[P290] 组件 checkpoint 分片落盘: ...\data\checkpoints\whole_brain_joint\step_20（25/25 组件, 29 片, 最大 499.389MB）
```

`step_20/manifest.json` 摘录：

```
version                : wb_components_v2_sharded
format                 : shard_dir
global_step            : 20
n_components           : 25
n_files                : 29
max_shard_mb           : 500
cloud_safe_mb          : 2048
max_file_mb            : 499.389
ok_size_under_shard_mb : True
ok_size_under_cloud_mb : True
```

单文件体积 top：

```
component_00_language_region__part002.pt   499.39 MB
component_00_language_region__part001.pt   495.39 MB
component_00_language_region__part000.pt   494.56 MB
optimizer.pt                               196.26 MB
component_15_vision_generative_model.pt     56.38 MB
```

即：GB 级 `language_region` 组件被切成三片（最大 499.389 MB）——
**500 MB 硬线在生产实测成立**，且远低于 WPS 2 GB 上传上限。

### 3.3 续训回载 smoke

```
.venv\Scripts\python.exe scripts\whole_brain_train.py --steps 2 --resume data/checkpoints/whole_brain_joint
[P264] 续训加载: ...\step_20 → 25/25 组件 OK, 0 失败, base_step=20 optimizer=True
[P264] 续训模式: resume=data/checkpoints/whole_brain_joint base_step=20 ckpt_interval=20
```

损失自续训前尾值 5.718 → 5.464 → 5.330 连续下降，**分片目录可无损回载**（含优化器状态）。

### 3.4 回归边界

`tests/test_brain_train_chain.py` → 6 failed / 31 passed / 1 skipped。失败均为
`TTTVisualPerceptionEncoder` 缺 `named_parameters` / `state_dict` 的**既有 API 不匹配**，
以及一处计数断言（`test_chain_activation_report: assert 56 == 46`）——**与本专项无关、为既有问题**，
未在本专项修改。

## 四、已知限制与下一步

1. **L3 治理未落地（本专项仅完成 L1 / L2）**：`data/`、`tmp/` 仍在 WPS 云盘同步范围内；
   需将二者移出同步目录——涉及宿主云盘配置（硬件 / 设施边界），留待确认后执行。
2. ~~`scripts/purge_project.py` 尚未扩展清理**存量**超大 checkpoint~~ → **已完成（见 六）**：
   2026-09-14 通过新增 `phase2i_archive_oversize_checkpoints()` 归档 7 个历史超大单文件（14,935.45 MB）。
3. 存在**不可按 dim0 切分**的对象时，`ok_size_under_shard_mb` 可能为 `false`，仅告警不阻断——
   作为硬线兜底而非强一致保证。
4. 旧单文件 checkpoint 仍可被 `--resume` 读取（向后兼容），但**不会自动迁移**为分片目录。
5. ~~4 个仍被活配置 `resume:` 指名的单文件**保持原样未动**~~ → **已完成（见 六.4）**：
   2026-09-14 通过 `scripts/migrate_oversize_ckpt_to_shards.py` 将其**无损迁移**为 `<stem>/`
   分片目录，同步改写 4 个 `resume:` 配置并令消费端支持分片目录回载，随后归档原单文件
   4 个 / 6,840.75 MB。

## 五、产物

- `src/common/L2_0_tools/modeling/checkpoint/tensor_shard.py` —— 分片引擎（新，207 行）
- `scripts/whole_brain_train.py` —— `_write_shards` / `_read_ckpt` / `_resolve_ckpt` / `_read_ckpt_limits` 分片落盘与目录式回载（改，852 行）
- `tests/test_p290_ckpt_shard.py` —— 专项测试（新，206 行）
- `configs/unified_training.yaml` —— `checkpoint_governance.max_shard_mb` / `cloud_safe_mb`（改）
- `scripts/purge_project.py` —— §2i 存量超大单文件归档（v1.1 改；v1.2 增 `_superseded_by_shard_dir` 取代规则）
- `scripts/migrate_oversize_ckpt_to_shards.py` —— 存量超大单文件 → `<stem>/` 分片目录无损迁移工具（执行分片，新）
- `src/whole_brain/assembler/checkpoint_loading_mixin.py` —— 消费端发现分片目录（`manifest.json`）并回载（执行分片，改）
- `configs/train_tasks/whole_brain_{resume_b,resume_b2,resume_c,int8_resume}.yaml` —— `resume:` 改指分片目录（改，本地未入库）
- 验证方式：`.venv\Scripts\python.exe -m pytest tests/test_p290_ckpt_shard.py -q`（`PYTHONPATH=src`）

## 六、存量超大 checkpoint 清理（2026-09-14）

### 6.1 目的

L1/L2 只保证**新**落盘的 checkpoint 合规（`step_<N>/` 分片、单片 ≤500 MB）；
盘上仍遗留 P290 改造前的 GB 级历史单文件（如 `components_30.pt` 6.3 GB），
既超 500 MB 硬线又超 WPS 2 GB 上传线。本节对这部分**存量**做一次受控回收。

### 6.2 实现（`scripts/purge_project.py` v1.1）

新增 `phase2i_archive_oversize_checkpoints()`，并加 `--only oversize_ckpt` / `--dry-run`：

```
.venv\Scripts\python.exe scripts\purge_project.py --only oversize_ckpt            # 正式
.venv\Scripts\python.exe scripts\purge_project.py --only oversize_ckpt --dry-run  # 预演
```

判定与保护（三重，均 config / 结构驱动，无硬编码）：

| 规则 | 依据 | 动作 |
|------|------|------|
| 尺寸闸门 | `checkpoint_governance.max_shard_mb`=500（PyYAML 读取，正则/常量兜底） | `≤` 阈值跳过 |
| 合规分片豁免 | 路径含 `step_<N>` 段（`SHARD_DIR_RE`） | 硬跳过，绝不触碰 |
| 配置引用保护 | ① 相对路径精确出现在 `configs/**/*.{yaml,yml,json}`；② 位于 `checkpoint_loader.training_outputs` 登记目录下 | 保留 |

移除方式仍遵循既有约定：`safe_move()` 保留相对结构搬到 `data/_purged/data/checkpoints_oversize/`（**不真删**，可回滚）。

### 6.3 结果

```
阈值: > 500 MB                        归档 7 个文件 / 14935.45 MB
                                      受引用保留 4 个，合规分片 30 个
```

归档（→ `data/_purged/data/checkpoints_oversize/`）：

```
components_30.pt        6304.3 MB
components_20_q8.pt*    2682.7 MB   *实际保留（见下）
components_{40,60,80,100}.pt   1822.3 MB ×4
components_{40,80}_int8.pt      670.9 MB ×2
```

保留（仍被活配置 `resume:` 指名，本轮未动；**后于 §6.4 已迁移回收**）：

```
data/checkpoints/p165_trained/cognitive_matrix_core.pt   1664.9 MB
data/checkpoints/whole_brain_joint/components_20.pt      1822.3 MB
data/checkpoints/whole_brain_joint/components_20_q8.pt   2682.7 MB
data/checkpoints/whole_brain_joint/components_20_int8.pt  670.9 MB
```

被引用的 4 个点位于 `whole_brain_{resume_b,resume_b2,resume_c,int8_resume}.yaml` 的 `resume:`
与 `unified_training.yaml` 的 `training_outputs`/阶段来源；清理后逐一复检**均存在**，
`data/checkpoints/whole_brain_joint/step_20/` 合规分片 **30 个原样保留**。

### 6.4 存量分片化迁移（执行分片，2026-09-14）

§6.3 保留的 4 个单文件既超 500 MB 硬线，又被活配置 `resume:` 指名——不能直接归档。
本轮对其做**无损分片化迁移**再回收原单文件，分三步：

**(1) 无损迁移**（`scripts/migrate_oversize_ckpt_to_shards.py`，复用具名 `_write_shards`）：

```
.venv\Scripts\python.exe scripts\migrate_oversize_ckpt_to_shards.py           # 迁移 + 往返校验
.venv\Scripts\python.exe scripts\migrate_oversize_ckpt_to_shards.py --verify  # 仅复校
```

单文件 → `<stem>/` 分片目录（`component_<idx>_<name>.pt` + `manifest.json`；dims 超限者沿
dim0 二级切分为 `__part{NNN}.pt`）。迁移后 4 个目录（均 ✅硬线 ✅云端）：

```
whole_brain_joint/components_20/        25 组件  29 文件  最大 499.389 MB
whole_brain_joint/components_20_q8/     25 组件  31 文件  最大 499.054 MB
whole_brain_joint/components_20_int8/   25 组件  26 文件  最大 498.756 MB
p165_trained/cognitive_matrix_core/      1 组件   4 文件  最大 493.167 MB
```

往返校验（`_sd_equal`）：分片回载的张量字典与源单文件**逐一比对全等**方通过
（int8 量化条目按 `{q, scale, dtype, shape}` 无损）。

**(2) 消费端适配**（`checkpoint_loading_mixin.py`）：原扁平 `*.pt` 扫描看不见分片目录，
`_load_training_checkpoints` 并列发现各搜索目录下含 `manifest.json` 的子目录，经新增
`_read_shard_dir()` 回载为统一结构；`_apply_ckpt_sd_to_regions` 增加 `wb_components_v2_sharded`
前置分支（读 `components[name]["state"]` 逐组件匹配——否则 meta 非 dict 键令 nested 判定失效而恒 0）。
4 个 `resume:` 配置同步改指分片目录（`resume_b/b2` → `components_20`、`resume_c` →
`components_20_q8`、`int8_resume` → `components_20_int8`；后者原误置顶层的 `resume:` 一并规整到 `train:` 下）。

**(3) 归档原单文件**（`purge_project.py` 新增 `_superseded_by_shard_dir` 规则）：同名
`<stem>/manifest.json` 存在且 `format=="shard_dir"` 且 `ok_size_under_shard_mb` 为真 → 单文件已被
无损取代，**优先归档**（覆盖「配置引用 / 受保护目录」保留判定——否则 `p165_trained` 作为
`training_outputs` 受保护目录会阻止回收）。

```
.venv\Scripts\python.exe scripts\purge_project.py --only oversize_ckpt --dry-run
阈值: > 500 MB   归档 4 个 / 6840.75 MB   [分片目录已取代] ×4
  cognitive_matrix_core.pt 1664.9 / components_20.pt 1822.3
  components_20_int8.pt 670.9    / components_20_q8.pt 2682.7
.venv\Scripts\python.exe scripts\purge_project.py --only oversize_ckpt
```

归档后 `data/_purged/data/checkpoints_oversize/` 累计 11 个文件 / 21,776.20 MB
（= §6.3 的 14,935.45 MB + 本轮 6,840.75 MB）；4 个原单文件原位均已消失，
4 个分片目录与既有 `step_20/`（30 片）原样保留。回归验证：

```
pytest tests/test_p290_ckpt_shard.py -q                       → 10 passed
python -m py_compile scripts/purge_project.py \
    scripts/migrate_oversize_ckpt_to_shards.py \
    src/whole_brain/assembler/checkpoint_loading_mixin.py      → exit 0
```

### 6.5 回滚

```
# 如需回滚：归档保留了原相对结构（data/_purged/.../checkpoints_oversize/data/checkpoints/<...>）
Copy-Item data\_purged\data\checkpoints_oversize\data\checkpoints\* data\checkpoints\ -Recurse -Force
```

`data/_purged/` 在 `.gitignore` 内，归档产物不入库；30 天后确认无问题再物理删除。
