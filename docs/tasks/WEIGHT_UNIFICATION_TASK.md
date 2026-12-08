# P2-C：全脑权重统一专项方案

> **文档版本**：v1.0  
> **创建日期**：2026-07-16  
> **优先级**：P2（工程完善阶段，依赖 P1 已完成）  
> **关联文档**：TASK_ROADMAP_REMAINING.md §四、WHOLE_BRAIN §19

---

## 一、问题陈述

### 1.1 现状

全脑模型训练存在 **多源权重叠加问题**，当前同一套参数有 3 条加载路径：

```
H1: hybrid 模式 → pretrained_inject → GGUF/GPTQ/AWQ 种子注入
H2: WeightRegistry → StorageLayer → safetensors 权重（hash校验）
H3: torch.load → tiandao_main.pt / checkpoint_e*.pt（降级兜底）
```

**问题**：
1. 三条路径可能加载不同版本权重，缺乏统一性保证
2. 训练后保存 `tiandao_main.pt` + 四分离 `data/weights/separated/` 双重写入，格式不统一
3. `CognitiveWeightStack` 已实现但未与单一格式深度绑定
4. 存在 `.pt`/`.safetensors`/`.pth`/`.npy` 四种格式共存
5. 权重命名空间未规范——各模块内部命名不一致

### 1.2 目标

**单一权重文件体系**：所有训练进度和权重版本都由一套格式管理。

## 二、任务拆解

### 2.1 `P2-C1`：全脑权重命名空间规范 — 难度: 中，工作量: 0.5d

**产物**：`docs/design/WEIGHT_NAMING_SPEC.md`

**内容**：
- 所有 `model.layers.*` 权重命名规范（保持当前 nn.ModuleDict keys）
- 扩展模块 `_extension_modules.{name}.*` 前缀规范
- 版本号语义：`{major}.{minor}.{patch}-{step}-{phase}`
- `weight_meta.json` 格式定义（含 sha256、step、loss、phase、timestamp）

**验收**：命名规范文档产出，现有权重文件可据此归类

### 2.2 `P2-C2`：统一权重保存/加载接口 — 难度: 中，工作量: 1.5d

**产物**：修改 `WeightRegistry` + 新增 `WholeBrainCheckpoint`

**实现**：

```python
# 新增 L2_0_tools/modeling/weights/whole_brain_checkpoint.py
class WholeBrainCheckpoint:
    """全脑单一检查点管理器"""

    def save(step, loss, optimizer, scheduler, model, extensions):
        """保存为单一 safetensors 包: whole_brain_v{version}_{step}.safetensors"""
        # 1. 合并 model state_dict + 所有 extension_modules state_dict
        # 2. 写入 weight_meta.json（step/loss/hash/phase/timestamp）
        # 3. 写入 optimizer/scheduler state_dict 为独立文件

    def load(path_or_version):
        """从 safetensors 恢复全脑状态"""
        # 1. hash 校验
        # 2. model.load_state_dict(strict=False)
        # 3. 各 extension_modules.load_state_dict(strict=False)
        # 4. 恢复 optimizer/scheduler

    def list_checkpoints():
        """列出所有可用版本"""
```

**改动点**：
- `trainer.py` 中的 save_checkpoint 调用替换为 `WholeBrainCheckpoint.save()`
- `bootstrap.py` 中三级优先级简化为二级（hybrid种子 → WholeBrainCheckpoint）
- `WeightRegistry` 新增 `save_whole_brain()` / `load_whole_brain()`

**验收**：保存 → 重启 → 加载 → 推理结果一致（P2-C5 联合验证）

### 2.3 `P2-C3`：迁移零散权重到统一格式 — 难度: 低，工作量: 1d

**产物**：迁移脚本 `scripts/migrate_weights.py`

**操作**：
1. 扫描 `data/weights/` 下所有 `.pt`/`.pth`/`.npy` 文件
2. 自动转换为 `whole_brain_v{version}_{step}.safetensors` 格式
3. 将 `data/weights/separated/` 目录下的四分离权重合并回主包
4. 原文件备份到 `data/weights/archive/`

**4个npy文件处理**：
- `data/params/` 下的 `.npy` 认知矩阵参数合并进主 safetensors
- 旧 `.pt` 检查点转换后移到 `data/weights/archive/`

**验收**：所有权重可加载为 safetensors，旧文件已归档

### 2.4 `P2-C4`：废弃权重叠加管道多源合并 — 难度: 中，工作量: 0.5d

**产物**：简化 `bootstrap.py` 的权重加载逻辑

**操作**：
- 移除 `bootstrap.py` 中 H3 降级路径（torch.load checkpoint）
- `WeightStackPipeline` 改为只接收 `WholeBrainCheckpoint` 版本历史
- `CognitiveWeightStack` 的叠加策略保持不变，但数据源统一为 safetensors 格式

**保留**：
- `CognitiveWeightStack` 的 4 种叠加策略继续使用
- pretrained_inject（hybrid模式）保留（作为外部知识注入，不冲突）

**验收**：权重加载路径从 3 条减少为 2 条（hybrid种子 + WholeBrainCheckpoint）

### 2.5 `P2-C5`：验证 — 保存 → 加载 → 推理一致 — 难度: 低，工作量: 0.5d

**产物**：`tests/test_weight_consistency.py`

**测试用例**：
1. 创建小规模模型，执行 3 步训练，记录 loss 和 hidden
2. `WholeBrainCheckpoint.save()` 保存
3. 新建 orchestrator，`load()` 恢复
4. 验证 step、loss、hidden 完全一致（允许 1e-6 误差）

**验收**：`pytest tests/test_weight_consistency.py -v` 全部通过

---

## 三、依赖关系

```
P2-C1（命名规范）
    ↓
P2-C2（统一接口）
    ↓
P2-C3（迁移零散文件）← 可并行
P2-C4（废弃多源合并）← 依赖 P2-C2
    ↓
P2-C5（验证测试）← 依赖 P2-C2 + P2-C3
```

## 四、风险与缓解

| 风险 | 概率 | 缓解 |
|------|:----:|------|
| 权重转换丢失精度 | 低 | safetensors 支持 fp16/bf16 无损保存 |
| 旧 checkpoint 加载失败 | 中 | 保留 archive 副本 + 降级到 WeightRegistry 原始路径 |
| 四分离权重与主包不一致 | 低 | 迁移后 Hash 校验 + 分离写入变为可选 |
| optimizer state 不兼容 | 中 | 放宽 strict=False，新训练自动重建 |

## 五、交付物清单

| 文件 | 类型 |
|------|:----:|
| `docs/design/WEIGHT_NAMING_SPEC.md` | 设计文档 |
| `src/common/L2_0_tools/modeling/weights/whole_brain_checkpoint.py` | 新增核心模块 |
| `scripts/migrate_weights.py` | 迁移脚本 |
| `tests/test_weight_consistency.py` | 验证测试 |

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*WEIGHT_NAMING_SPEC.md+WholeBrainCheckpoint+migrate_weights.py, 10/10测试通过*
