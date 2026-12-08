# P742 EraMoEGate（MoE 世代专家门）禁用根因核实与禁用态守卫修复

> 状态：✅ 核实完成 + 守卫修复已落地（2026-10-16）
> 线别：架构缺口②专项（P507 遗留）
> 类型：根因归因（离线实证复现）+ 禁用态最小修复
> 作者：豆包（生成模型版本不可见——按规则 U 如实标注，未编造模型名）
> 生成方式：AI 离线探针复现（tmp/ 隔离脚本）+ 代码行证据 + 全量日志扫描
> 生成日期：2026-10-16
> 工具来源：天道系统项目 AI 工作流（文档溯源规则 U）
> 复核：待独立复核

---

## 一、任务范围

核实"架构缺口②：era_moe_gate 已禁用"是否真是缺口、根因是什么、恢复前提是什么。
禁用提交 `205ec46b`（2026-10-16 16:27）记录：light 装配（d_model=64）下 Qwen 专家
（0.5B-0.8B / 24-28 层）全链路前向失败 + 循环重建 = 内存大头 / CPU 空转 →
`unified_training.era_moe_gate.enabled=false`。本专项给出代码级根因结论。

## 二、核实结论

### 2.1 禁用处现状（证据）

- 配置：`configs/services/training/unified/unified_training.yaml`
  `era_moe_gate: enabled: false`（memory_reclaim 段 enabled=true / every_n_steps=200 不变）。
- 开关读取：三处调用点（`training_step_mixin.py`、`whole_brain/training/__init__.py`、
  `training_engine.py`）均直接读完整 `unified_training.era_moe_gate.enabled`（24b9d817
  已修开关源误用 `_mr_cfg` 的问题），禁用时 `_gate=None` → 不构造、不注册专家（0 专家
  注册路径），其余装配零回归。
- **但禁用态并非干净路径（本轮新发现）**：`_gate=None` 时仍有 3 处无守卫引用
  `_gate.num_experts`，每次触发步抛 `AttributeError: 'NoneType' object has no attribute
  'num_experts'`，被外层 try/except 吞掉并一次性打印。当前日志实测证据：
  - `logs/tiandao.log:4314/4317`（2026-10-16 17:40:54，WholeBrainTrainer 路径，
    PID 31520）
  - `logs/tiandao.log:9644`（2026-10-16 17:52:55，L5_1 系统层路径）
  零回归成立（异常不扩散），但日志噪声证明禁用守卫不完整。

### 2.2 P507 前向失败根因（代码级，本轮离线复现定位）

**根因：P274 统一词表 clamp 把专家 embedding 强制裁成 2048 行，真实 token id ≥2048
即 embedding 查表越界。**

代码级证据链：

1. `src/common/L4_0_engines/modeling/self/assembling/model.py:711-720`：
   `[P274 统一词表] 全脑语言侧恒用 unified char 2048` —— **所有**运行时
   SelfAssemblingModel 在构造末尾被强制 `self.vocab_size = get_vocab_capacity()`
   （=2048），覆盖第 647 行 spec 驱动的 `min(151936, hw_max_vocab)`。这是 P94/补丁5
   的系统级设计决策（防止 BPE 大词表泄漏进 light char 管线）。
2. 专家切片实测（`data/weights/assembly_cache/*/lang_layer_assembly.pt.embedding.pt`）：
   - qwen2.5-0.5b: `layers.embedding.weight (2048, 896)`
   - qwen3-0.6b: `(2048, 1024)`；qwen3.5-0.8b: `(2048, 1024)`；deepseek-r1-1.5b: `(2048, 768)`
   而 spec.json 记录 `vocab_size=151936`（qwen3.5 为 248320）——**切片只保存了
   2048 行**，与 P274 clamp 一致（装配时同样被裁）。
3. 离线复现（`tmp/diagnose_era_moe_rootcause.py`，真实代码路径
   `EraMoEGate._get_expert_model` 重建 qwen2.5-0.5b）：
   ```
   [diag] model.vocab_size=2048 embedding.shape=(2048, 896)
   [diag] PASS ids<1000 (v9合成): logits(1,16,2048) hidden(1,16,896)
   [diag] PASS ids<2048: logits(1,16,2048)
   [diag] FAIL ids max=50000 (真实tokenizer量级): IndexError: index out of range in self
   ```
   与禁用提交记录的异常串 `"index out of range in self"` **逐字吻合**。
4. v9 全脑验证（P507 文档）当时 PASS 的原因也由此解释：验证用合成 ids
   `randint(0,1000)` < 2048 行，永不越界；light 真实运行批次含 ≥2048 的 id →
   每个专家前向即抛错 → `expert_batch_losses` 捕获置 1e9 → 每触发步重建 24-28 层
   模型（GB 级）→ 预算换出 → 下一步再重建 = 内存大头 + CPU 空转。
5. 旁证：存活日志中 "batch 前向失败" 原始栈已无留存（backend_err.log 中两条
   "index out of range" 为 OpenCV 相机 UVC 错误，非 PyTorch）；205ec46b 注释与
   yaml 注释（"维度不匹配"）为当时人工归因记录，本轮以复现实证坐实机制。

**结论：这不是索引写错/区域切片错位的小 bug，而是 P274 系统级词表约束与 BPE 专家
词表的架构性冲突。**

### 2.3 memory_reclaim 生效核实

- 配置：`memory_reclaim.enabled=true, every_n_steps=200`（钩子在
  `training_step_mixin.py:874-884`，每 `_current_step % 200 == 0` 打日志
  `[P726] 内存回收: step=N gc.collect 释放 M 对象`）。
- **全量日志扫描（logs/ 全部文件，python errors='replace'）：`内存回收` 0 命中、
  `gc.collect` 0 命中**。[P726] 的 10 条命中全部是他线因果补注册/屏幕帧日志，与
  内存回收无关。
- 原因（结构推断，日志证据支持）：本轮运行（PID 31520，17:37 起）统一训练步推进
  极慢——`[P726] 屏幕帧已接入批次(step=0)`@17:45 → `(step=10)`@18:06，约 0.5 步/分；
  系统约 24 分钟自然重启一轮。**每轮步数 ~12 < 200，回收阈值在重启前永远不可达。**
  即：memory_reclaim 名义启用、实际休眠（阈值与重启周期结构性不匹配）。

### 2.4 "30 参数闭合"现状（P711/P720/P721 主线）

- P721 已完成归因：30 = shard 有（1727）但 merge 时点遍历不到（1697）的键，根因 =
  组件 train_step/forward 中懒创建的参数（boot 时不存在），非键名不一致。
- §九 新落盘闭合表：候选参数逐项 FOUND（实证闭合），文档状态"待独立复核"。
- 与 era_moe_gate 无关，属活性链治理另一主线；本专项不展开。

## 三、决策：B（根因已定位，恢复存在架构级阻塞，保持 disabled）

理由：

1. 最小修复方向只有两条，均不成立：
   - **a) 前向前 clamp ids 到 <2048**：可消除 IndexError，但专家实际只能使用 BPE
     行 0-2047（约占 151936 的 1.3%），预训练权重绝大部分永不参与计算，MoE 失去
     语义意义——"能跑但假"，违反活性链判定矩阵（能运行+无效果=假）。
   - **b) 专家重建时绕过 P274 clamp（用真 vocab 151936）**：现有切片只有 2048 行，
     `load_state_dict(strict=False)` 形状不匹配被静默丢弃 → embedding 随机初始化，
     前向=垃圾输出；必须重新 `generate_expert_regions` 全量反量化 4 专家（切片体积
     膨胀 ~80 倍：embedding 3.6MB→272MB/专家），且 light 管线是 char-2048 体系，
     喂给真 BPE 模型的 input_ids 语义根本不对——需先有真实 BPE 输入管线。
2. 即恢复前置 = 重建全量词表切片 + 真实 BPE id 管线对接 + 驻留内存重测，属于
   架构工程，超出"最小修复"范围，不在本轮实施。

## 四、本轮改动（禁用态守卫修复，最小且零行为变更）

| 文件 | 改动 |
|---|---|
| `src/whole_brain/training/__init__.py` | 行342 条件补 `_gate is not None`：`(_ids is not None and _gate is not None and _gate.num_experts ...)` |
| `src/common/L4_0_engines/training/whole_brain/training_engine.py` | 行474 同上补守卫 |
| `src/common/L5_1_system/training_step_mixin.py`（**他线在途清单文件，仅工作区编辑，不纳入提交**） | 行730 诊断日志参数 `_gate.num_experts` → `getattr(_gate, "num_experts", 0)` |

效果：`era_moe_gate.enabled=false` 时禁用路径不再抛 AttributeError；enabled=true
路径行为完全不变（守卫是纯增量保护）。

## 五、验证证据

- `py_compile` 三个改动文件：OK。
- `unified_training.yaml` 解析 OK（enabled=false / memory_reclaim 段完整）。
- `scripts/architecture_audit.py`：WARNING 5 条（CODE-LEN 文件超长）全部为存量文件；
  本线改动仅给 training_engine.py +1 行（该文件本已 1036 行超限，非新增 WARNING）；
  ERROR 3 条（REG-001 adb_sensor_bridge / xpu_worker_client / inbox_merge_service）
  均为存量未注册模块，与本线无关。**无新增 WARNING。**
- 重启验证：未做主动重启（系统自然重启周期 ~24min）。**下次自然重启后
  `logs/tiandao.log` 应不再出现 `[P507] gate装配/训练异常: AttributeError("'NoneType'
  object has no attribute 'num_experts'")`——此条标记为"重启后生效待验证"。**

## 六、恢复条件清单（满足全部才可重新 enabled=true）

1. **输入管线对齐**：统一训练批次的 input_ids 语义与专家词表一致——要么 light 管线
   产出真实 BPE id（≥2048），要么专家切片/重建与 char-2048 体系对齐（需重新设计
   专家输入投影，而非直接查表）。
2. **全量词表切片重建**：`generate_expert_regions` 时临时豁免 P274 clamp（专家目标
   vocab=151936/248320），重新反量化生成 4 专家全量 embedding/lm_head 切片（bf16
   ~272MB/专家），落盘后核对切片行数 == spec vocab。
3. **驻留预算重测**：全量切片下单专家驻留内存实测（当前预算 max_resident=2、
   单专家数 GB 级），确认 32GB RAM 下 memory_reclaim + 自然重启周期内不触发内存
   峰值；建议把 memory_reclaim.every_n_steps 从 200 降到与重启周期匹配（如 20-40），
   否则回收永远休眠。
4. **离线探针先行**：恢复前先跑 `tmp/diagnose_era_moe_rootcause.py` 扩展——ids
   范围覆盖真实批次分布，4 专家全 PASS 且 loss 有梯度，再开 enabled=true。
5. 启用后观察首轮日志：`[P507] EraMoEGate 注册 4 个世代专家` 出现、无
   "批次前向失败"、内存曲线平稳（对比禁用基线）。

## 七、诚实边界

- "真实批次中 ≥2048 的 id 具体由哪个数据源产出"（P732 文本桥？还是真实 tokenizer？）
  本轮未逐源取证——只证明了"只要 id≥2048 必崩"的机制与复现异常串吻合。
- 离线探针只重建了 1 个专家（qwen2.5-0.5b）；其余 3 专家的切片行数值同型（均 2048），
  机制相同，但未逐一复跑。
- memory_reclaim"阈值不可达"为日志步数+重启周期推断，未实测 gc.collect 本身效果。
