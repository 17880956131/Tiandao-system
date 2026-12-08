# P996 脑液offload空张量注入根因闭合：绑定外部组件参数保护专项

> 溯源署名（规则U）：作者 = 天道系统工程协调线（OrganizeAgent 统筹，4 路子智能体静态取证 + 主编排亲读核验）；
> 生成日期 = 2026-11-03；生成工具 = 豆包 AI 助手（桌面端，模型版本不可见，不编造模型名）；
> AI 代理标识 = 多智能体协作（S uperDoubaoAgent ×4：注册表激活链 / offload 释放链 / 意识注入生成链 / 全库替换点扫描）。

## 〇、一句话结论

P995（compact / embedding 维度防御）落地后，注入者仍复发（生产 PID 67284，21:03:55-21:04:46 铁证窗口）。
**根因 = 三处 offload `p.data = torch.empty(0)` 递归清空参数树；brain_fluid 经 bind 机制把
cognitive_system / concept_decoder 注册为子模块，被 parameters() 递归连带清空。**
本轮修复 = 三处 offload 站点显式跳过绑定外部模块的参数（保留 brain_fluid 自身冻结参数的内存释放）。
**防御 → 根因闭合。**

## 一、复发铁证（现行运行期时间线，logs/tiandao.log 共享读模式取证）

| 时刻 | 事件 |
|---|---|
| 21:03:52 | `=== 模块动态激活检查 ===`；意识注入（写 numpy 缓冲，与损坏无因果——P995 排查已排除） |
| 21:03:55 | 统一模块注册表初始化（115 实例 / 2578 模块）；`[激活成功] brain_fluid.tick` 等 |
| 21:03:55 | **首错** `mat2 must be a matrix, got 1-D tensor`（e2e_language_bridge L770 → freq_prob_concept_decoder L401 → freq_prob_enhanced_fourhead L115 prob_encoding `prob_gate_vocab_proj(prob_gate)`） |
| 21:03:56 | `[P907§十二] brain_fluid offload: brain_fluid (529877061 参数) 内存已释放` |
| 21:04:46 | P995 守卫首报 `embedding.weight 维度异常: shape=(0,) numel=0`（num_embeddings=2048 / embedding_dim=128 仍健康，唯独 .weight 被整体替换） |
| 21:06:27 | 第二次 bootstrap 重建，offload 新实例（14405906 参数）；注册表 total_params 1.07B → 43.4M |

## 二、根因裁决

### 2.1 注入机制（已提交代码，非未提交回归）

三处 `p.data = torch.empty(0)` 整对象替换 Parameter.data 为 shape=(0,) 1-D 空张量（Parameter 对象不变，持引用方同步失效）：

1. `src/common/L2_0_tools/connectors/runtime_orchestrator.py` L195-196 —— **首错窗口 firing 点**（日志格式 `[P907§十二] brain_fluid offload` 完全吻合）；
2. `src/whole_brain/assembler/dynamic.py` L695-696 —— 装配期 offload（本窗口 `peek_instance 返回 None` 未触发，同模式）；
3. `src/common/L5_2_services/orchestrators/unified/training/orchestrator.py` L525-526 —— 冻结组件 offload（freeze 名单含 brain_fluid，offload_min_params=50M；本窗口未见该格式日志，同模式防御）。

### 2.2 三目标进入参数树的路径（bind 子模块注册）

- `whole_brain_system._wire_brain_fluid`（L521-534）与 `bootstrap_adapter._bind_brain_fluid_post_init`（L380-387）
  把活组件 bind 进 BrainFluidOrchestrator：
  - `bind_upper_matrix / bind_lower_matrix` → `_bound_upper / _bound_lower = cognitive_system`
    （nn.Module 属性赋值 = 子模块注册，parameters() 递归扫到）；
  - `liquid_bridge.bind_concept_storage / bind_cognitive_matrix` → `liquid_bridge._bound_concept_storage / _bound_matrix / _bound_hardening`
    = freq 概念解码器（snn/brain/fluid/orchestrator.py L314-322；liquid/variants/cognitive_bridge.py L300-302/L325-332）。
- 损坏三目标与绑定对象一一对应：
  - A) `concept_decoder.embedding.weight` → shape=(0,)（2048×128 嵌入层，P995 守卫实证）；
  - B) `CognitiveMatrixCore._state_param` → 0 元素（matrix/core.py L761 reshape 崩溃点）；
  - C) `freq_prob_enhanced_fourhead prob_gate_vocab_proj.weight` → 1-D（F.linear mat2 崩溃点）。

### 2.3 排除清单（4 路子智能体交叉验证收敛，勿重查）

意识注入只写 numpy（perception.py L388-393 → CognitiveConsciousnessMatrix.matrix）；`_fuse_state`
（core.py L533-579）只算不写回；parameter_diffusion_engine.py L291 有双形状守卫（L285/L289）；
delta_rule_mixin L159 死代码无外部调用；8 个 git M 文件 diff 与空张量无关（offload_scheduler
swap_in 有形状守卫、precision_governance 保形状、loop_quota_gate 纯配额、P987/P986/P988 均不写损坏目标）；
P902 mmap 挂健康权重、dimension_extension 扩维非空（低风险）；pyc 陈旧漂移已排除（fourhead pyc
头 mtime/size 与源码 10-05 00:54:13 一致）；**FourHeadLanguageModel（vocab=250000, d_model=896）
为独立模型且 21:04:32 才初始化（晚于首错），与损坏目标无关**（P995 损坏的 embedding 是 vocab=2048 的
concept_decoder，非该模型）。

## 三、修复实施（Edit 直改核心代码，禁 P*_patch*.py 补丁脚本）

三处 offload 站点零化前构建 **skip-set**：遍历
`mod._bound_upper / mod._bound_lower / mod.liquid_bridge._bound_concept_storage / _bound_matrix / _bound_hardening`
的 `parameters()`，按 Parameter id 跳过；offload 参数统计 `_n_off` 改为仅统计实际清空参数（诚实口径，
不再把绑定外部模块算入"已释放"）。getattr 默认 None，非 BrainFluidOrchestrator 组件自动空集不跳过。

- `runtime_orchestrator.py` L193-209（firing 点，主修复）；
- `whole_brain/assembler/dynamic.py`（同模式，装配期防御）；
- `unified/training/orchestrator.py`（同模式，训练准入防御）。

修复保留 offload 内存释放意图（brain_fluid 自身冻结参数仍 `empty(0)` 清空，P866 内存红线不回归），
仅保护绑定活组件不被误伤。P995 三层防御（matrix/core.py `_get_compact_state()`、e2e_language_bridge
`text_to_token_seq` embedding 守卫、get_current_state 原状）不回退。

## 四、验证（可测判据，全部实测）

| 判据 | 结果 |
|---|---|
| py_compile（3 个修复文件） | PASS（rc=0） |
| 行数（readlines 物理行口径） | runtime_orchestrator 848 ≤1000 ✓；dynamic 999 ≤1000（规则 G 边界，余量 1）；unified/training/orchestrator 1698（**存量** 1685 已超限，基线 14 内既有项，非本次新增） |
| 规则 G 点名文件 | matrix/core.py 846 ≤1000 ✓；e2e_language_bridge.py 907 ≤1000 ✓（本轮未触碰） |
| 架构审查 WARNING | 14 = 基线 14，零新增（首版编辑曾致 dynamic 超限 1004 → 压缩后 999 回线，复审确认） |
| 规则 M（编号闸门） | P996 grep + 索引双查零占用（最高 P995） |
| 规则 G（新文档） | 本文档 ≤500 行 |
| 规则 U（溯源署名） | 见页首（作者/生成日期/工具来源齐备，模型版本不可见不编造） |

## 五、诚实三态与残余

- **已闭合**：注入者点名（三处 offload × bind 子模块注册），修复代码落地并全过闸门；P995 防御升级为根因闭合。
- **未决（诚实报告）**：
  1. **修复需重启生产才生效**——offload 在启动/激活路径，当前 PID 67284 运行正常（Flask 5050 HTTP 200、
     内存 free=13.6GB），**未重启、未触碰生产进程**。是否重启由用户定夺（低内存水位与 P866 互制约时需一并权衡）。
  2. unified training freeze offload 站点未在本次日志窗口观察到 firing（训练准入未触发该路径），同模式已一并防御；
     其解析对象是否为同一 BrainFluidOrchestrator 复合体，待训练窗口实证。
  3. 架构审查 ERROR 5 条（REG-001 未注册模块：audio_worker_client / adb_sensor_bridge / xpu_worker_client /
     glyph_encoder / xpu_training_worker_client）为存量/他线状态，非本轮文件，验收口径不计 ERROR。
  4. dynamic.py 现 999 行（规则 G 边界）——后续任何编辑需注意余量。
- **残余防御抓手**：P995 守卫在 `_state_param` 1-D / embedding 非 2-D 时落 WARNING 日志，仍作为未来
  "防御生效" 观察点；根因闭合后预期生产不再新增该类 WARNING（需重启后观察）。

## 六、git 提交范围（规则 S：并发流/多执行线提交责任）

仅 add 本线文件：`src/common/L2_0_tools/connectors/runtime_orchestrator.py`、
`src/whole_brain/assembler/dynamic.py`、`src/common/L5_2_services/orchestrators/unified/training/orchestrator.py`、
本文档 + `_P系列专项文档统一索引.md` 登记行。他线 M/??（含 configs/weights/weight_registry.yaml、
four_head_model.py、offload_scheduler.py、P986-P995 文档等）一律不 add，提交前 git status 复核。
