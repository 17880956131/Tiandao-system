# P1014 CheckpointWrapper 下标缺陷的系统性判定与修复边界

| 溯源字段 | 值 |
|---|---|
| 作者 | AI 执行线（OrganizeAgent 编排，规则U 要求的署名主体=AI 代理） |
| 生成模型 | 不可见（按规则U 不编造模型名） |
| 生成日期 | 2026-11-07 |
| 生成工具来源 | PowerShell 7 / 项目 .venv python 3.10.16 / git |
| 关联提交 | `1fa01e3`（单点解包）、`047a4f3`（3 文件契约解包）、`a382af8`（core 整树解包） |
| 关联实例 | PID 75628（重启前）、PID 66004（首轮重启）、PID 88520（第二轮重启，当前） |

## 一、缺陷本体

`src/common/L2_0_tools/training/train_system/gradient_checkpoint.py:21` 的 `class CheckpointWrapper(nn.Module)`：

- 被包模块挂在 `self.module`（`_modules["module"]`）；
- 定义了 `__getattr__`（属性透传到内层）；
- **未定义** `__getitem__` / `__len__` / `__iter__`。

训练装配期 `apply_checkpointing`（调用点 `orchestrator.py:634` / `trainer.py:98` / `whole_brain/unified_optimizer_mixin.py:390`）递归把命中 `checkpoint_layers` 的子树包成 wrapper，**包括 `nn.ParameterList` / `nn.ModuleList` 这类可下标容器**。任何对容器的 `wrapper[i]` / `len(wrapper)` / 迭代都抛 `TypeError: 'CheckpointWrapper' object is not subscriptable`。

这不是单点，是**接口契约缺失 + 包装范围过宽**的复合缺陷。

## 二、实测站点清单（PID 66004，16:36:27–16:50:39，去重后 8 类消息 329 行）

| 站点 | 日志匹配串 | 行数 | 修复归属 |
|---|---|---|---|
| S1 | `CognitiveMatrixCore: 概念流生成失败` | 6 | `047a4f3`（`matrix/core.py` 解析出 dec 后解包） |
| S2 | `unified_multimodal_encoder: 语义级文本编码降级（回退字符级）` | 26 | `047a4f3`（`language_hub.py` 单例 forward 入口自解包） |
| S3 | `[P770] text_cls 真实生产失败(回退randn)` | 11 | 同 S2（同一个 `LanguageUnderstandingHub` 单例） |
| S4 | `connectors.invoke: 调用 graph_fusion_layer.forward / language_understanding_hub.forward / mixture_of_experts.forward / self_assembling_model.lm_forward 失败` | 48×4 | `047a4f3`（`connectors/ops/invoke.py` 查到 inst 后解包） |
| S5 | `tiandao.e2e_language_bridge: P69 语义驱动 compact 失败(降级静态态)` | 94 | `a382af8`（把解包范围从 `core.concept_decoder` 扩到整个 `core`） |

## 三、为什么第一版单点修复无效

`1fa01e3` 只在 `e2e_language_bridge.py:776`（`core.concept_decoder.generate()` 之前）解包 `core.concept_decoder` 子树。而同一文件 `:728` 的 `core.forward(visual_feat=...)`（P69 分支）在该行**之前**执行，且其下标点经 `compression_compat_mixin.py:35 → core.py:533 _fuse_state → core.py:775 _get_compact_state` 落在 `core` 其余子树里，被拆范围够不到。隔离验证复现：仅解 concept_decoder 时旧范围**仍抛** `not subscriptable`；解整个 core 后才通过。

## 四、改在哪个层的判定（含被阻塞的根治路径）

- 最干净的根治位置是 `gradient_checkpoint.py` 的 wrapper 自身：补 `__getitem__/__len__/__iter__` 委托到 `self.module`，一处修完全部消费点。
- **该文件在 git 中是脏文件**（` M`），未提交 diff 属他线在途（P1006 `__getattr__` 透传 + P1007 `use_reentrant=False`）。按规则S（精确 pathspec、禁止夹带他线改动），**本轮不得提交该文件**，故退到"消费点按契约解包 `.module`"。
- 契约 = 递归 `named_children()`，遇 `CheckpointWrapper` 即 `setattr(parent, name, child.module)` 原地重挂**同一个** `nn.Module` 对象（Parameter 不复制，隔离验证 `data_ptr` 前后全等）；`eval/no_grad` 下包装层本就透传，解包不改数值。

## 五、第二轮重启后的实测对照（这是本文件的核心结论）

| 指标 | PID 66004（仅 1fa01e3 生效，观察窗 +18~32 min） | PID 88520（047a4f3 + a382af8 生效，观察窗 +18.4 min） |
|---|---|---|
| `not subscriptable` 总行数 | 329 | **19** |
| S1 概念流生成失败 | 6 | **0** |
| S4 connectors 四类各 | 48 | **0** |
| S2 语义级文本编码降级 | 26 | **12** |
| S3 `[P770] text_cls` | 11 | **3** |
| S5 `P69 语义驱动 compact 失败` | 94 | **2** |
| `language_understanding_hub.forward 失败` | 48 | **2** |

**判定：显著收敛但未归零。**"四类站点归零（S1 + S4）"成立；S2/S3/S5 由百量级降到个位数，仍存在。

## 六、残留原因（证据支持的解释，不是猜测）

- 残留报错最早出现于 **17:14:55**，而训练步从 **17:10:59** 起（`[P361] 组件 ... 训练成功` 首条时间）。
- 解包实现带**一次性幂等守卫**（`_ckpt_unwrapped` 置位后不再解），而训练装配会**再次**把层包成 wrapper。于是"推理侧解过一次 → 训练重新包上 → 守卫已置位不再解 → 后续推理再次命中 wrapper"。
- 该解释与时间序完全吻合（残留全部落在训练启动之后），但**未做逐次包装计数验证**，标为"证据支持的推断"，不作为已证结论。

## 七、未修与待决

1. **根治层 `apply_checkpointing` 未修**：它仍会把 `ModuleList/ParameterList` 一并包装。`gradient_checkpoint.py` 为他线在途脏文件，本轮不可提交。
2. **一次性守卫的取舍未定**：可选 (a) 去掉一次性守卫、每次推理前解包（保正确、付每次遍历开销）；(b) 在训练装配结束后统一解包（需改装配侧文件）；(c) 等 `gradient_checkpoint.py` 干净后在该 wrapper 补协议（根治但需排队）。
3. 三条路径都需要**下一次重启**才能验证，本轮不给"已修复"结论。

## 八、重启后归零判据（可直接复用）

```powershell
# 主判据：五站点匹配串在新 PID 段计数应为 0
Get-ChildItem logs\modules\*_<新PID>.log |
  Select-String -SimpleMatch -Pattern 'not subscriptable'
# 分站点
# 'P69 语义驱动 compact 失败' / '概念流生成失败' / '语义级文本编码降级'
# 'text_cls 真实生产失败' / 'graph_fusion_layer.forward 失败'
# 'language_understanding_hub.forward 失败' / 'self_assembling_model.lm_forward 失败'
# 'mixture_of_experts.forward 失败'
```

注意：同一行会被 2–3 个模块日志镜像重复记录，比较时必须先按消息体去重（本项目实测 329 行对应 8 类唯一消息）。

## 九、2026-11-09 补：根治层已落地（第四节原定路径）

### 9.1 为什么现在能改

第四节判定"最干净的根治位置是 wrapper 自身补 `__getitem__/__len__/__iter__`"，当时该文件是**他线在途脏文件**（` M`，含 P1006 `__getattr__` 透传 + P1007 `use_reentrant=False`），按规则S 不可提交，故退到消费点契约解包。

2026-11-09 该文件已随 `96f639c3` 落库，工作区不再有他线未提交改动。本轮实测确认 `git diff --stat` 仅本轮新增 11 行、无夹带，根治条件成立。

### 9.2 改动内容

`src/common/L2_0_tools/training/train_system/gradient_checkpoint.py`，在 `CheckpointWrapper.__getattr__` 之后新增：

```python
    # [P1014] 下标/长度透传：__getattr__ 不拦截双下方法，被包装的
    # ModuleList/ParameterList 经 checkpoint 包装后 outer[i] 抛
    # TypeError: 'CheckpointWrapper' object is not subscriptable。
    # 消费侧虽有 3 处 _unwrap_ckpt_wrappers 解包兜底，但解包只在生成/装配路径调用，
    # 任何未解包的索引即崩。此处直接代理到被包装模块，解包逻辑保持幂等不变。
    def __getitem__(self, index):
        return self.module[index]

    def __len__(self):
        return len(self.module)
```

规模：`1 file changed, 11 insertions(+)`。

### 9.3 验证（`tmp/p1014_verify.py`，真实 torch 执行，输出 `tmp/p1014_verify.txt`）

| # | 用例 | 结果 |
|---|---|---|
| 1 | `nn.ParameterList` 包装后 `wrapper[1]` | 可用，且与原始 `pl[1]` **同一 Parameter 对象**（`is=True`），shape `(8,)` |
| 2 | `len(wrapper)` | 3，与原始一致 |
| 3 | `nn.ModuleList` 包装后 `wrapper[2]` | 可用，返回 `Linear` |
| 4 | `_unwrap_ckpt_wrappers` 解包后 | 类型恢复 `ParameterList`，下标仍可用、对象未变——**解包与代理幂等并存，不冲突** |
| 5 | 包装态 `forward + backward` | `loss=0.8795498`、`grad_fn=SumBackward0`、`linear.weight.grad` 非空、`grad_norm=2.0885`——梯度链完好 |
| 6 | `eval` 态透传 | 输出 shape `(3, 4)` |

`py_compile` 通过；`scripts/architecture_audit.py` 报告 CRITICAL 0 / ERROR 6 / WARNING 17，**无一条命中本文件**，判定无新增。

关于 `__iter__`：未显式实现。Python 序列协议在缺少 `__iter__` 时自动退化为按整数下标迭代直到 `IndexError`，而被包装的 `ModuleList/ParameterList.__getitem__` 越界即抛 `IndexError`，迭代可正常终止，故不补。

关于 `SequentialCheckpointWrapper`：它包装的是 `nn.Sequential`，存在同类缺陷，但不在 P1014 点名范围，本轮按边界克制未改（留作独立项）。

### 9.4 生产验证条件（仍未达成，不得宣称已修复）

本次改动对当前运行进程（PID 148692，已加载旧字节码）不生效；且 `configs/services/training/unified/unified_training.yaml:85-87` 仍是：

```yaml
  gradient_checkpointing:
    enabled: true
    checkpoint_layers: []
```

`[]` 是显式空清单，不是 `null`，`orchestrator.py:617-621` 的三语义把它解析为空列表 → 扫描后包装 0 层（日志实证 `10:29:43 扫描 8 组件, 实际包装 0 层, cfg=[]`）。**包装从未发生，本修复在真实运行中一次都没有被走过。**

解除条件（三选一，均需重启）：
- (a) `checkpoint_layers: null` → 触发"全模块包装"分支（`should_checkpoint` 在未配置模块时返回 `self._enabled`，即所有模块一律 True），代价 = 全量重算；
- (b) 填入真实层名清单 → 只包装命中层，代价可控；
- (c) 保持 `[]` 并接受"梯度检查点在本系统未启用"，同时把 `enabled: true` 改为 `false` 消除"启用却零包装"的语义矛盾。

在这之前，P1014 的验收判据只能是"单测通过 + 根治层就位"，**不是"生产已修复"**。

---

## 十、2026-11-09 12:48 复核：双路径实况与 `null` 分支的真实代价

### 10.1 生产窗口实测（PID 148692，未重启）

```
10:29:43 [P866-P2] 梯度检查点: 扫描 8 组件, 实际包装 0 层, cfg=[]
10:38:25 [P866-P2] 梯度检查点接线完成: 扫描 76 个 nn.Module 组件, layers=[]
```

即**两条接线路径都在跑**，不是只有一条：

| 路径 | 代码位置 | 组件数 | 配置读数 | 实际包装 |
|---|---|---|---|---|
| 统一优化器 Mixin | `unified_optimizer_mixin.py:387-403` | 8（`_trainable_components`） | `cfg=[]` | 0 层 |
| 编排器 | `orchestrator.py:639` | 76（`nn.Module` 组件） | `layers=[]` | 0 层 |

此前本文件只在 §9.4 记录了 `10:29:43` 一条，实际两条路径各自独立打点，均零包装。

### 10.2 `null` 分支语义更正（§9.4 (a) 的表述过轻）

原文称 `(a) checkpoint_layers: null` → "所有模块一律包装"。逐行核实 `apply_checkpointing`（`gradient_checkpoint.py:195-229`）后，真实行为更重：

- `:221-224`：`checkpoint_layers is None` 时，对**每个** `named_children()` 调 `manager.should_checkpoint(full_name)`；该方法在模块未登记 `_per_module_config` 时返回全局 `self._enabled`（`:128-133`），此时为 `True` → 每个 child 都 `wrap_module`。
- `:226-227`：**无条件**递归 `apply_checkpointing(child, manager, checkpoint_layers)`，此时 `checkpoint_layers` 仍为 `None` → 进入 wrapper 内部继续对子层包装。

结果是**全层级嵌套包装**（每层都套 `CheckpointWrapper`），而非"仅顶层一层"。代价是前向重算在每一层发生，在 31.4GB 板载内存、训练 WS 6.0GB 的当前水位下不可接受。

`checkpoint_layers=[]` 的语义则明确：`:214` 进入选择性分支，`full_name in []` 恒假、`any(layer.startswith(full_name+".") for layer in [])` 恒假 → 零命中、0 层，与 `unified_optimizer_mixin.py:371-382` 三语义注释一致。

### 10.3 本轮决定：不改 `checkpoint_layers`

| 候选 | 结论 | 依据 |
|---|---|---|
| 填具体层名 | **不做** | 层名必须是组件的**顶层 child 名**（`:215` 精确匹配），无法离线静态确定；填错=白付重算代价或仍旧 0 层 |
| `null` 全扫 | **不做** | 全层级嵌套包装（10.2），代价不可接受 |
| `enabled: false` | **不做** | 能消除语义矛盾，但等于关闭机制，与"让修复可被验证"的目标相反；且属用户未授权的取舍 |

因此 `P1014` 当前仍处"根治层就位、生产未验证"状态，与 §9.4 结论一致。要让 `CheckpointWrapper.__getitem__` 被真实走到一次，需先确定一个真实层名（或授权全包），再重启。

### 10.4 `SequentialCheckpointWrapper` 同类缺陷仍在，但没有修复面

`:66-84` 的 `SequentialCheckpointWrapper` 只把子模块放在 `self.module_list`，自身未暴露 `__getitem__` / `__len__`，与 `CheckpointWrapper`（`:59-63` 已修）同类。但：

- 全仓检索 `wrap_sequential` 仅命中定义（`:147`）与其自身返回（`:156`），**无生产调用点**；
- `SequentialCheckpointWrapper` 只在单测中被直接构造（`tests/test_gradient_checkpoint.py:121`）。

即修它不会产生任何生产可验证面，与 §9.4 一致，继续留作独立项，不并入本轮。

### 10.5 溯源

- 复核时间：2026-11-09 12:48–12:55（Asia/Shanghai）
- 复核依据：`logs/tiandao.log`（窗口 10:18:26 → 12:48:42，21,587 行）、`tmp/gcp_log.txt`（4 条 GCP 原文）、`gradient_checkpoint.py:128-156 / 195-229`、`unified_optimizer_mixin.py:351-405`
- 执行者：Doubao（豆包）AI 代理；生成模型版本：本次运行不可见，按规则U 不臆造
- 相关记录：`P1018_运行期日志核对_20261109.md` §8.5（同一批读数的日志核对视角）
