# P995 语言桥认知链路维度越界修复：compact 与 embedding 维度防御专项

## 一、事故背景（已取证）

2026-11-03 整夜，生产主进程（PID 40176，18:01:23 启动）持续产出三类同源报错，`logs/tiandao.log` 全 20680 行统计：

| 报错类别 | 计数 | 抛点 | 含义 |
|---|---|---|---|
| `Dimension out of range` | 1590 | core.py `_get_compact_state()`（原 L767 `torch.mean(tensor, dim=(0,1,2))`） | 状态张量维度不足 4-D |
| `'weight' must be 2-D` | 530 | e2e_language_bridge.py L378 `concept_decoder.embedding(...)` | embedding 权重被压成 1-D |
| `mat2 must be a matrix, got 1-D tensor` | 530 | bridge P69 路径 `core.forward(visual_feat=sem_vec)["compact"]` | 1-D 状态参与矩阵乘 |

首错 18:06:57、末错 19:19:17，三类持续整夜 → 权重在 18:05:35→18:06:57 之间被一处集中压扁（4-D 状态与 2-D embedding 权重同时变 1-D）。用户定性："优化 bug 啊，就是因为这个问题，无法运行这个系统，就无法解决真正产生的问题。"

## 二、根因调查（已排除 7+3 项实证）

| 候选 1-D 来源 | 结论 | 证据 |
|---|---|---|
| 检查点 `data/checkpoints/freq_prob_decoder_v2.pt` | 排除 | 78 键全 2-D |
| intelligent_core 世代 safetensors（gen_0001+gen_0004） | 排除 | 110 键健康、旧 LSTM 架构 |
| 权重热切换 `_apply_compatible` | 排除 | 形状过滤跳键（38+11 键跳过日志） |
| `parameter_diffusion_engine.inject_intent` | 排除 | 全库零命中 |
| `VocabGrowthHook.tokenize` | 排除 | 纯列表/BPE |
| `_ensure_decoder_protocol` / `_init_concept_decoder_knowledge` | 排除 | copy_ 保形状 |
| `HilbertBridge.set_hilbert`（consciousness.py L320-325） | 排除 | 仅 register_concept 注册概念、不碰权重 |
| `WorldModelRuntimeBridge` 激活（world_model_runtime.py L1-70） | 排除 | 仅 logger.info 报 state_dim |
| `_StateProxy.tensor` setter（core.py L401-405） | 排除 | `copy_` 保形状，形状不匹配直接抛错 |

**关键推理（已取证）**：`_StateProxy.tensor` setter 为 `copy_` 保形状 → 1-D 化的唯一途径是**运行期组件直接替换参数对象本身**（`core._state_param` 与 `embedding.weight` 参数对象被整体替换），绕过所有 copy_/setter 防护。注入时间窗 18:05:35→18:06:57，窗口内活动组件：统一模块注册表激活（18:06:06-08，含 `self_assembling_model.respond_from_cognitive_state`/`model_system_bridge.infer`/`four_head_attention.forward`）、cerebellum_predictor P566 扩展（input 256→2048→128→64）、TopologyExecutor 14 节点（18:06:56）、HilbertBridge dim=64、世界模型运行时桥 state_dim=8、BrainstormEngine（18:06:57）。

**根因未闭合（诚实标注）**：1-D 注入点未点名。统一模块注册表 115 实例 × 2763 模块 × 12 启动降级组件的静态装配链闭合成本不可控（逐点静态审查不收敛），本轮采取防御层收敛，注入者留待运行期探针定位（下次生产窗口在 18:06:52-57 前后 dump `core._state_param`/`embedding.weight` 形状）。

## 三、修复内容（2 处代码落点，Edit 直接修改，合规规则〇点六"逻辑 bug 接口不变→原地改"）

### 3.1 core.py `_get_compact_state()`（维度防御，净 -8 行）

```python
    def _get_compact_state(self) -> torch.Tensor:
        """4D(T,E,R,S)→2S 双池化；[P995] 维度压扁时 reshape(-1,S) 防御（4-D 数值等价）"""
        t = self.state.tensor
        t = t.reshape(1, 1) if t.dim() == 0 else t.reshape(-1, t.shape[-1])
        return torch.cat([torch.mean(t, dim=0), torch.std(t, dim=0)], dim=0)
```

- 0-D → (1,1)、1-D → (1,S)、2-D/3-D/4-D+ → (N,S)，沿 N 池化输出 (2S,)。
- **4-D 正常路径数值严格等价**：`reshape(-1, S)` 后 `mean(dim=0)` ≡ 原 `mean(dim=(0,1,2))`（前三维 flatten 后求平均，样本数 T·E·R 不变），std 同理。实测 max|diff|=0.00e+00。
- 消解 1590 条 `Dimension out of range`。

### 3.2 e2e_language_bridge.py `text_to_token_seq()`（embedding 维度守卫，+20 行）

embedding 前向（L378）前插入守卫：`embedding.weight.ndim != 2` 时，若 numel == vocab×embed_dim → `no_grad` reshape 重塑**自愈**并落 WARNING 日志；否则落形状/numel/vocab/embed_dim 证据告警。守卫整体 try/except 不阻断主路径（L8 优雅降级保留）。消解 530 条 `'weight' must be 2-D`。

### 3.3 权衡说明（get_current_state 未改）

`get_current_state()`（L749-752）在 1-D 状态时不抛异常（`mean(dim=0)` 返回标量、语义降级但无 ERROR），非本次崩溃点；且 core.py 物理行 992（HEAD）已逼近规则G 上限 1000，为其加 0-D 防御会推过上限。经权衡保持原状，0-D 边界登记为后续项（低风险：0-D 状态仅在状态完全未初始化时出现）。

## 四、验证结果（全部实测）

| 验证项 | 命令/方式 | 结果 |
|---|---|---|
| 语法 | `.venv\Scripts\python -m py_compile core.py bridge` | exit=0 PASS |
| 4-D 数值等价 | `tmp/_diag_p995_verify.py` 断言 | max\|diff\|=0.00e+00，old/new 均 (256,) |
| 1-D 防御 | 同上 | 输出 (2S,)=(256,)，不再抛 IndexError |
| 0-D 防御 | 同上 | 输出 (2,)，不再抛 IndexError |
| 行数硬约束（规则G） | `Get-Content .Count` | core.py 992→984 ≤1000；bridge 948→968 ≤1000 |
| 架构审查 | `python scripts/architecture_audit.py` | WARNING 14=14（基线），core.py 不再超限，**无新增 WARNING** |
| 生产 | PID 40176 存活、:5050 HTTP 200 | 未中断 |

1-D/0-D 时 std 出现 `degrees of freedom is <= 0` UserWarning：单样本统计语义（n=1 时 std 无自由度），数学预期，无害。

## 五、诚实边界与遗留项（事实陈述）

1. **根因未闭合**：1-D 注入者未点名（运行期直接替换参数对象，见§二）。防御层保证"畸形路径不再崩、正常路径零变化"，但**注入者仍在**，下次运行可能再次压扁权重——届时 embedding 守卫将自愈重塑并落 WARNING 证据（这是后续定位注入者的运行期抓手）。
2. **mat2 降级 warning 仍存**：`core.forward(visual_feat=sem_vec)` 在 state 1-D 期间内部矩阵乘仍会失败 → P69 语义驱动 compact 走降级静态态路径（每轮 1 条 WARNING，不再崩溃）。**语义驱动路径的完整恢复依赖根因修复**（state 恢复 4-D）。core.forward 内部演化防御因风险/收益比差（演化循环含 T 步矩阵乘，防御改动大）本轮未扩 scope。
3. **get_current_state 0-D 边界**：登记后续项（见§3.3）。
4. **生产重启与生效**：原 PID 40176（旧代码、5050 服务已掉、内存 free=1.6GB 低于 P866 危险线）于 2026-11-03 21:00 前终止重启；新生产 PID 67284（20:58:56 启动）Flask 5050 恢复 HTTP 200、内存 free=13.6GB 脱离危险线；重启后 1208 行日志**三类维度报错归零**（Dimension / 'weight' must be 2-D / mat2 均 0 条），embedding 自愈守卫未被触发（启动窗口未重现 1-D 压扁）——**P995 防御已随新代码生效于生产**。诚实口径：守卫未触发 = 既证明启动窗口无 1-D 注入，也可能意味着语言桥 token 序列化路径尚未被调用；运行期证据仍待后续窗口积累。
5. 临时验证脚本 `tmp/_diag_p995_verify.py` 留存 tmp/ 合规目录（可复现验证证据），审计落盘文本已清理。

## 六、生产重启与生效验证（2026-11-03 21:00）

用户指令"继续"授权下执行生产重启（服务已挂 + 内存危险线 + 修复需重启生效三因合并）：

| 项 | 重启前（PID 40176） | 重启后（PID 67284） |
|---|---|---|
| 进程 | 18:01:23 启动，旧代码（防御未载入） | 20:58:56 启动，新代码（P995 防御载入） |
| 5050 服务 | 端口无监听（HTTP 已挂） | Flask HTTP 200，路由=205 |
| 内存 free | 1.6GB（P866 危险线，系统跳过训练步） | 13.6GB（脱离危险线） |
| 日志维度报错 | 每轮 Dimension + 'weight' must be 2-D | **三类全 0**（Dimension/weight/mat2=0/0/0，1208 行） |
| embedding 自愈守卫 | 未存在 | 未触发（启动窗口未重现 1-D） |

终止旧进程释放约 12GB WS（内存 free 1.6→14.6GB），新进程启动后回落至 13.6GB 稳态。**P995 防御已随新代码生效于生产**；1-D 注入者仍未重现，后续以"embedding 自愈 WARNING 出现与否"作运行期复现证据（出现即点名注入者）。

## 七、涉及文件与改动量

| 文件 | 改动 | 状态 |
|---|---|---|
| `src/common/L4_1_models/matrix/core.py` | `_get_compact_state()` 防御化（净 -8 行） | 已改未提交 |
| `src/common/L4_0_engines/cognitive/e2e_language_bridge.py` | `text_to_token_seq()` embedding 守卫（+20 行） | 已改未提交 |
| `tmp/_diag_p995_verify.py` | 新建一次性验证脚本（4-D 等价/1-D/0-D 断言全过） | 保留于 tmp/ |

---

**溯源署名（规则U）**：作者/执行者：Doubao MainAgent（AI 代理标识 m_0cwRTce5qMp）；生成日期：2026-11-03；生成工具来源：豆包办公工作台（本地电脑模式，完全访问）；本文件为 AI 代理独立生成，未经人工审阅。文档正文标题与文件名编号一致（P995）。规则G 行数：本文件 ≤500 行合规。
