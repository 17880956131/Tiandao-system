# P680 世代体系设计——基座 + delta 演化链（可训练量化世代）

> 用户拍板：世代=基座+增量演化链，非全量快照链。本文档为唯一设计真源。

---

## 一、世代本质（不可偏离）

- **gen_001 = 全脑首次训练完整权重**（几十 GB 级）→ 世代文件夹内 ≤500MB/片切片存储（**基座**）。
- **gen_002+ = 在基座上认知纠正产生的参数更新 delta**（几十 MB 级）→ 独立世代文件夹存增量，**不覆盖**。
- **完整权重 = gen_001 基座切片拼回 + Σ 所有 delta**。
- **认知梯度 = delta 本身（相邻世代差）+ 方向余弦**。
- 索引持久化保证锚点：世代链索引 YAML（每代 delta 文件 + 基座引用 + loss + alpha + 方向余弦）。

## 二、世代文件夹规范

### 目录结构
```
data/generations/
  gen_001_<model>_<stage>_base/          # 基座世代（gen_001）
    shards/
      chunk_0000.nshard  (≤500MB)
      chunk_0001.nshard  (≤500MB)
    index.yaml
  gen_002_<model>_<stage>_delta/         # delta 世代
    delta_chunk_0000.nshard  (≤500MB)
    index.yaml
  gen_NNN_chain.yaml                     # 世代链索引（全局）
```

### 命名：`gen_NNN_<model>_<stage>_<mode>/`
- mode ∈ {base, delta, quant8_base, quant8_delta}。

### ≤500MB 切片规则
- 单文件 >500MB 必须切片（如 gen_012/013/015 的 1037MB 整文件 → 切为 3×~346MB）。
- shards 归并为 gen_001 基座切片（热更新缓存 assembly_cache 与 current 保持现状，职责=当前世代可替换切片）。

## 三、世代链索引 YAML 格式（含认知梯度字段）

```yaml
chain_version: 1
base: gen_001_system_core_base
generations:
  - gen: gen_001
    mode: base
    shards: [chunk_0000.nshard, chunk_0001.nshard]
    loss: null
  - gen: gen_002
    mode: delta
    parent: gen_001
    delta_files: [delta_chunk_0000.nshard]
    loss: 0.0457
    alpha: 0.5
    direction_cosine: 0.91   # 认知梯度：与上代 delta 方向余弦
    delta_norm: 0.0215
```

## 四、可训练量化世代设计（关键技术约束）

**【依据溯源：可训练量化=既有 QAT 设计意图，非新发明】**
- `docs/validation/P155_知识蒸馏与量化压缩专项方案.md` §三：训练中动态压缩=**量化感知训练 QAT**（量化参数直接参与训练、梯度反传）；推理侧=PTQ/硬件自动选量化级别；风险对策"量化后质量下降→QAT+混合精度"。
- `docs/validation/P151_算法机制验证与统一专项优化方案.md` 任务1：WholeBrainTrainingEngine 集成量化压缩钩子，验收=训练 N 步后权重文件大小不增长、loss 不显著上升。
- `docs/validation/P171_视频生成技术奇点观察与天道项目应对方案.md`：训练推理循环中持续量化压缩。
- `docs/validation/P224_P155训练推理循环引擎端到端验证与XPU硬件检测修复.md`：训练推理循环引擎（推理采集→自监督训练→更新权重→下一次推理）。
- **世代切片=QAT 产物**；术语两分：**训练侧=QAT（可训练量化世代）/ 推理侧=PTQ（推理专用只读量化，GGUF 式）**。世代存储属训练侧 QAT 语义。

**世代量化切片 = 可再训练权重参数，不是"量化后必须反量化才能训练"的推理专用格式**：

1. 量化世代切片（quant8）加载后**直接可训练**：参数进优化器、梯度可流经、loss 可反传——训练不经"反量化"前置。
2. 量化 = 存储层空间优化（≤500MB 切片内再压缩），非训练层门槛。
3. 与第三方冻结推理量化（DeepSeek GGUF Q4_K_M：推理反量化、frozen=true）**严格区分**——全脑世代量化可训练。
4. **training_generation.py L364 "世代权重反量化"路径：仅限推理/导出/兼容展示，禁止作为训练前置**。
5. 可训练性实现：缩放因子随参数持久化（scale 作为 buffer 与权重同存）；高精度主路径 + 量化传输存储（forward 反量化到高精度算 loss/梯度，权重仍 quant8 存储，梯度回写时量化）。
6. 术语并入 P679："可训练量化世代" vs "推理只读量化"。

## 五、代码改造点（P681 落地）

| 文件 | 改造 |
|------|------|
| weight_registry.py | push_generation/get_generation_path 适配世代文件夹+切片 |
| training_generation.py | 反量化路径仅限推理/导出，禁止训练前置；"世代快照"注释改"世代增量" |
| generation_evolution_mixin.py | push/加载适配世代文件夹 |
| bootstrap_adapter.py | 世代栈加载=基座拼回+按序叠加 Σdelta → 当前完整权重 |
| shard 保存/加载 | 加载链向后兼容或一次性迁移后统一 |

## 六、废弃概念

"世代快照"独立概念废弃（见 P679 术语真源）。

## 七、诚实边界

- 本设计为拍板规格；落地迁移与代码改造见 P681。
- delta 链此前未落地：现有 generations（gen_001-016）均为全量 .pt 快照，**= 基座候选**，后续训练才产生真 delta。
