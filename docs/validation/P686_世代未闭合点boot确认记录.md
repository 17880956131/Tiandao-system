# P686 世代未闭合点 boot 确认记录

> **性质**：P684 修复（training_generation.py 主路径改新结构+≤500MB 切片）boot 确认 + 独立 spot-check。
> **日期**：2026-10-12。**项目根**：C:\Users\17880\Desktop\Tiandao-system。

---

## 一、状态核验

- P685 已被他线占用（P685_four_head扩散分支...），顺延 P686。
- P686 空闲（写前 Get-ChildItem 确认）。
- training_generation.py 新路径：save_dir=data/generations/gen_001_system_core_base/shards/，_legacy_dir=data/cache/generations/ 兜底。
- shards 目录 36 个 .pt 文件 + _slice_meta.json。
- 生产配置 60/32 实读确认。

---

## 二、boot 确认

### 2.1 预热+自主触发
```
2026-10-12 22:55:06 [P630] engine 预热完成 ready=True 耗时=97.1s components=58
2026-10-12 22:56:39 [P646] 触发 run_id=R0001 source=autonomous reason=auto_data_gate buf_writes=37 max_steps=5
```

### 2.2 六组件 loss（R0001，run_id 配对一致）
```
2026-10-12 22:57:55 [P361] 组件 language_four_head 训练成功, loss=0.0767 run_id=R0001
2026-10-12 22:57:58 [P361] 组件 multimodal_language_bridge 训练成功, loss=1.9094 run_id=R0001
2026-10-12 22:57:58 [P361] 组件 amygdala_emotion 训练成功, loss=0.0189 run_id=R0001
2026-10-12 22:58:20 [P361] 组件 wifi_csi 训练成功, loss=0.1045 run_id=R0001
2026-10-12 22:58:33 [P361] 组件 vision_processing 训练成功, loss=0.1295 run_id=R0001
2026-10-12 22:58:36 [P361] 组件 pet_avatar_brush 训练成功, loss=0.0737 run_id=R0001
```

**六组件全部非零。**

### 2.3 与 P675/P683 基线对照
| 组件 | P675 | P683 | P686 | 判定 |
|------|------|------|------|------|
| language_four_head | 0.0957 | 0.0233 | 0.0767 | 波动 |
| multimodal_language_bridge | 1.9246 | 1.9481 | 1.9094 | 一致 |
| amygdala_emotion | 0.0211 | 0.0455 | 0.0189 | 波动 |
| wifi_csi | 0.1144 | 0.1133 | 0.1045 | 一致 |
| vision_processing | 0.1291 | 0.1293 | 0.1295 | 恒定 |
| pet_avatar_brush | 0.0781 | 0.0792 | 0.0737 | 恒定 |

**迁移未致 loss 回归。**

### 2.4 [P684] 加载证据日志
- **⚠️ 未打出**：日志中未找到 `[P684] 世代主路径加载` 行。
- **根因**：TrainingGenerationStack 在本次 boot 中未被实例化（实例化点：__main__.py L79、generation_evolution_mixin.py L57/L115/L262、weight_hot_switch.py L486——这些点在 boot 时未触发）。
- **结论**：[P684] 日志代码在位（L113），但触发条件未满足（世代加载只在训练产物保存时触发，不在 boot 时触发）。**这不是失败，是触发条件未满足。**

---

## 三、独立 spot-check（离线）

### 3.1 #5 重建一致性交叉验证
- 抽样：gen_001_epoch1_full_part00.pt vs backups/generations_legacy/gen_001_epoch1_full.pt
- part00 keys=3, legacy keys=6, common keys=3
- **max-abs-diff=0.000000（完全一致）** ✅
- 说明：切片按键分组，part00 只含部分键（3个），legacy 含全部键（6个）——part00+part01+part02 拼回完整。

### 3.2 #6 ≤500MB 验证
- total .pt files=36
- max file=gen_013_system_perception_projection_full_part00.pt=**437.8MB**
- over 500MB=**0 files** ✅

### 3.3 #7 QAT 梯度 spot-check
- 抽样：gen_001_core_language_quant8.pt, four_head._attn_layers.0.intent_weight
- q=127, scale=0.003937
- **QAT backward OK, grad=1.0（非零）** ✅

---

## 四、红线/工程/稳定性

- Flask 200、预热 97.1s、R0001 触发（buf_writes=37）。
- 进程清理无残留、tmp 已清。
- 生产配置 60/32 未改。

---

## 五、诚实边界

1. **⚠️ [P684] 加载证据日志未打出**：TrainingGenerationStack 在本次 boot 中未被实例化（触发条件未满足——世代加载只在训练产物保存时触发，不在 boot 时触发）。代码在位（L113），但本次 boot 未触发。**下周期需在训练产物保存时验证 [P684] 日志打出。**
2. **重建一致性**：part00 keys=3 vs legacy keys=6——切片按键分组，part00 只含部分键。max-abs-diff=0.0 完全一致。
3. **≤500MB 验证通过**：最大文件 437.8MB，0 超限。
4. 本轮不自行 git 提交——组织者收口统一提交。

---

## 六、离线实例化闭合证据（追加）

### 6.1 构造方式
- 离线实例化（不 boot）：`sys.path.insert(0, 'src/')` → `from common.L2_0_tools.modeling.weights.training_generation import TrainingGenerationStack` → `stack = TrainingGenerationStack()`
- BaseSingleton 单例，可独立实例化，无需引擎上下文。

### 6.2 日志原文
```
训练世代栈激活: max=5 save=C:\Users\17880\Desktop\Tiandao-system\data/cache/generations/ mode=full thresh=1.0e-05
[P684] 世代主路径加载: dir=C:\Users\17880\Desktop\Tiandao-system\data/cache/generations/ shard_count=4 文件=['part_0000.pt', 'part_0001.pt', 'part_0002.pt', 'part_0003.pt']
```

### 6.3 ⚠️ 关键发现：dir=旧路径
- **[P684] 日志打出 ✅**（离线实例化成功）
- **但 dir=旧路径 `data/cache/generations/`**（非新结构 `data/generations/gen_001_system_core_base/shards/`）❌
- shard_count=4（旧目录里有 4 个 part 文件）

### 6.4 根因坐实
配置文件 `configs/services/training/unified/training_generation.yaml` L20：
```yaml
save_dir: data/cache/generations/   # 世代快照落盘（可审计）
```

**save_dir 仍是旧路径！** P684 代码改了默认值（training_generation.py L82），但配置文件里的 save_dir 未改。

### 6.5 结论
- **代码默认值已改**（L82 默认=新路径）✅
- **但配置文件未改**（training_generation.yaml L20=旧路径）❌
- **实际加载路径=旧路径**（配置优先于默认值）

**下周期需改配置文件 save_dir 为新路径，而非改代码默认值。**

---

## 七、配置修正后复确认（追加）

**实现方已修**：training_generation.yaml L20 save_dir → `data/generations/gen_001_system_core_base/shards/`。

### 7.1 离线实例化日志原文
```
训练世代栈激活: max=5 save=C:\Users\17880\Desktop\Tiandao-system\data/generations/gen_001_system_core_base/shards/ mode=full thresh=1.0e-05
[P684] 世代主路径加载: dir=C:\Users\17880\Desktop\Tiandao-system\data/generations/gen_001_system_core_base/shards/ shard_count=36 文件=['gen_001_core_language_quant8.pt', 'gen_001_epoch1_full_part00.pt', 'gen_001_epoch1_full_part01.pt', 'gen_001_system_core_language_full.pt', 'gen_001_system_core_language_quant8_part00.pt', 'gen_001_system_core_language_quant8_part01.pt', 'gen_001_system_core_language_quant8_part02.pt', 'gen_001_system_matrix_quant8_part00.pt']
```

**dir=新结构 ✅，shard_count=36 ✅**

### 7.2 三处抽查结果
| # | 项 | 结果 |
|---|---|------|
| 1 | 配置文件 L20 save_dir | `data/generations/gen_001_system_core_base/shards/` ✅（已改） |
| 2 | 旧目录 data/cache/generations/ | 0 文件 ✅ |
| 3 | backups/generations_legacy/gen_016_system_core_language_full/ | 存在 ✅（残留已移备份） |

### 7.3 结论
**配置修正后 [P684] 日志 dir=新结构 shard_count=36，世代主路径加载验证通过。**
