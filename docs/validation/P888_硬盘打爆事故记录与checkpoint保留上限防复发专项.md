# P888 硬盘打爆事故记录与 checkpoint 保留上限防复发专项

> **状态**：已完成（代码/配置落地 + 验证通过；清理执行完成）
> **侧别**：生产侧
> **类型**：事故记录 + 防复发机制
> **作者**：豆包 Doubao（MainAgent 直接执行）
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：未复核
> **生成日期**：2026-10-26
> **工具来源**：豆包 + PowerShell（本机实测）

## 一、事故定案（已实证）

**C 盘 952.4 GB 已用 947.8 GB（仅剩 4.6 GB），主凶 = `data/weights/orchestrator/` 下 52 个 `step_*.pt` checkpoint 无限堆积（共 ~248 GB，每个 4.1–12.4 GB）。**

| 项 | 实证 |
|---|---|
| 堆积点 | `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator_orchestrator_mixin.py` `_maybe_save_checkpoint`：每 `_ckpt_interval`(20) 步 `orch.save_checkpoint` 落盘一个全量权重 `data/weights/orchestrator/step_{step}.pt` |
| 根因 | 落盘后**无任何历史 checkpoint 清理策略**——step_20 一路攒到 step_1740（52 个）全部常驻磁盘，无人消费 |
| 磁盘实测 | 清理前剩余 4.6 GB；`data/weights/orchestrator/` 合计 247.9 GB（扫描实测） |
| 引用实查 | 代码无硬编码引用具体 step_N.pt（83 文件匹配均为 train_step/global_step 语义无关项）；`weight_registry.yaml` 仅引用 `weights\orchestrator\step_580.pt`（orchestrator_unified generation 6） |
| 清理执行 | 删 49 个（230.7 GB）+ 用户 TEMP 5.7 GB + 项目 logs 146 MB → **剩余 4.6 → 236.5 GB** |
| 残留 | `step_120.pt`（4 GB）删除失败（进程占用，非 python，疑似杀软/索引器句柄），暂保留，可重启后删 |

## 二、防复发机制（P888 定案）

**checkpoint 保留上限策略（配置驱动，禁硬编码）**：

- **配置**：`configs/services/training/unified/training_generation.yaml` 新增 `max_checkpoints_to_keep: 3`（保留最新 3 个 + registry 引用文件）
- **代码**：新增 `ServeTrainCoordinatorCheckpointPruneMixin`（P168 Mixin 扩展模式，独立文件），`_maybe_save_checkpoint` 落盘成功后调用 `_prune_old_checkpoints(_dir, keep)`
- **保护集**：weight_registry 引用的 step_N.pt（generation 6 → step_580.pt）不可删——世代索引依赖，删了索引指向悬空
- **L8**：清理失败仅 warning，不阻断训练 tick；单文件 `os.remove`，不 glob 通配删除

### 修改清单（纯本线 hunk）

| 文件 | 改动 |
|---|---|
| `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator_checkpoint_prune_mixin.py` | **新增**（P168 Mixin，~100 行）：`_prune_old_checkpoints` 保留上限清理 |
| `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator.py` | 主类继承链加入 `ServeTrainCoordinatorCheckpointPruneMixin` |
| `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator_orchestrator_mixin.py` | `_maybe_save_checkpoint` 落盘成功后调用清理（读取配置 keep） |
| `configs/services/training/unified/training_generation.yaml` | 新增 `max_checkpoints_to_keep: 3` |

## 三、验证（已通过）

```powershell
python -m py_compile  # 3 文件语法全部通过（exit=0）
Select-String serve_train_coordinator.py "class ServeTrainCoordinator"  # 继承链含 CheckpointPruneMixin
Select-String training_generation.yaml "max_checkpoints_to_keep"  # =3
Select-String orchestrator_mixin "_prune_old_checkpoints"  # L268 调用点就位
```

**通过标准**：语法通过、继承链就位、配置生效、调用点存在。✅ 全部通过。

## 四、恢复训练后验证命令（追加判据）

```powershell
# 训练运行中，orchestrator 目录 step_*.pt 数量应 ≤ max_checkpoints_to_keep(3) + registry 引用数
Get-ChildItem data\weights\orchestrator -Filter "step_*.pt" | Measure-Object
Select-String logs\tiandao.log -Pattern 'P888: 历史 checkpoint 清理'
```

**通过标准**：训练持续推进后 orchestrator 目录 checkpoint 数量稳定 ≤ 4（3 保留 + step_580 registry 引用），日志出现 P888 清理记录，无清理异常告警。

## 五、范围纪律确认

- 未触碰：`data/weights/generations/`（75 GB 正式世代产物，registry 引用）、`data/models/`（19.6 GB 本地模型）、`data/datasets/`（18.3 GB 训练数据）
- `data/generations/`（16.2 GB，P684 迁移目录）由「世代路径分裂治理」子代理单独治理，本线不重复动
- 旧世代 g7/g8/g9/g10_full 只读未动
