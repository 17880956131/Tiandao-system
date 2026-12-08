# P987 LiquidSynapse 线激活：delta_write 接线 / S_mem 遮蔽修复 / 进图策略 / 地址端口

> **作者**：P987 专项实施子代理（OrganizeAgent 派出，执行"要能力"路线）
> **生成日期**：2026-11-01
> **工具来源**：PowerShell 5.1 文件定位 + Read/Edit 精准修改 + `.venv\Scripts\python.exe` 探针实测；未编造模型名
> **AI 代理标识**：本文由 AI 编码代理按开发技能合同（doubao-coding-develop-backend-features）执行并如实记录
> **编号闸门留痕**：组织层 `scripts/allocate_p_number.py --next` 分配 987；写文档前 `Get-ChildItem docs/validation/P987*` + `Select-String .../_P系列专项文档统一索引.md -Pattern P987` 双查均零命中，采用本号。

---

## 〇、任务与路线

用户拍板"**要能力**"路线：激活 LiquidSynapse 线，让此前"零调用者死路径"的 `delta_write` 真正落进活的前向路径，并修掉向量化 T 循环里 S_mem 的局部影子遮蔽。四步接线全部**配置化、默认关闭=零回归**，探针实测数字真实。

目标文件范围（严格不越界）：
- `src/common/L4_1_models/snn/liquid_synapse.py`
- `configs/model/cognitive/liquid_synapse.yaml`
- `configs/services/training/unified/unified_training.yaml`
- `tmp/p987_probe.py`（验证阶段，产物权重隔离不回流全脑模型，P297）

---

## 一、改动前基线（预先存在状态，不归本轮成果）

| 项 | 改动前实测 |
|---|---|
| `delta_write` 调用者 | 全仓零调用者（死路径）；S_mem 实际恒零 |
| 向量化 T 循环（Integrator.forward） | 局部 `S_mem=torch.zeros(B,out_f,in_f)` 影子，恒零、从不写、从不回写注册 buffer（:398/:435，注释"只读 S_mem 恒零不写入"） |
| 注册 buffer `S_mem` | `register_buffer("S_mem", zeros(out_f,in_f))`（2D） |
| 读出 | `(S_mem @ x).detach()`（TFT-01：状态记忆刻意不反传） |
| 冒烟 `tests/test_smoke.py` | **685 passed**（72.71s） |
| 架构审查 `scripts/architecture_audit.py` | 总 2148 / CRITICAL 0 / **ERROR 5** / **WARNING 14** / INFO 2129（ERROR 为 5 个预存未注册模块，WARNING 全为预存 CODE-LEN 文件长度，均与本文件无关） |

配置加载机制（实读 `whole_brain_component_mixin.py:510`）：`comp_class(**init_kwargs)` 把整个 `config_section` 字典原样传给构造函数、**不做签名过滤**。因此 YAML 新增键必须有对应构造参数，否则实例化被 try/except 静默跳过——本轮三个类均已补构造参数。

---

## 二、四步接线与改动点清单

### 步骤1：接线 delta_write（活路径真实写入）

新增开关 `delta_write_enabled: bool = False`（默认关=零回归）。两条活路径均接线：

| 文件:行号 | 改动 |
|---|---|
| `liquid_synapse.py:55-56` | `LiquidSynapse.__init__` 签名加 `delta_write_enabled` / `addr_port_enabled` |
| `liquid_synapse.py:73-77` | 存储两个开关标志 |
| `liquid_synapse.py:244-247` | 逐帧活路径 `LiquidSynapse.forward`：`delta_write_enabled` 时真实调 `self.delta_write(k=x, v=syn_out)`（v=不含记忆反馈的突触输出，避免循环误差）。此前 `delta_write` 在此无调用点 |
| `liquid_synapse.py:446-447` | T 循环入口：`do_delta_write = syn.delta_enabled and self.delta_write_enabled`；`S_local = syn.S_mem.detach().clone()` |
| `liquid_synapse.py:484-492` | T 循环内批聚合 Delta 写入：`pred=einsum("oi,bi->bo",S_local,x_t)`；`err=syn_in.detach()-pred`；`S_local = S_local*decay + beta*einsum("bo,bi->oi",err,x_t)`（out-of-place 重赋值 + no_grad） |
| `liquid_synapse.py:268-269,290-291,340-341,347-348,364-365` | `LiquidSynapseLayer` / `LiquidSynapseTemporalIntegrator` 透传两开关 |

### 步骤2：修 S_mem 遮蔽 bug（状态真实落注册 buffer）

| 文件:行号 | 改动 |
|---|---|
| `liquid_synapse.py:443-447` | **删除**局部死影子 `S_mem=torch.zeros(B,out_f,in_f)`；运行态共享记忆 `S_local(out_f,in_f)` 直接从注册 buffer `syn.S_mem` 初始化 |
| `liquid_synapse.py:502-504` | T 循环末：`if do_delta_write: syn.S_mem = S_local.detach()`——状态**真实写回注册 buffer**（重新赋值，P140 reset 同款安全模式，非 inplace） |
| `liquid_synapse.py:132-136` | `delta_write` 内部由 inplace `self.S_mem *= decay; += outer` 改为 **out-of-place 计算 + `self.S_mem = new_S` 重新赋值**（消除版本号推进破坏活跃图的风险，沿用 reset()/生长块既有安全模式） |

**不破坏计算图的依据**：S_local 全程在 `torch.no_grad()` 下 out-of-place 重赋值；读出 `mem_out` 恒 `.detach()`（TFT-01 保留）；写回用重新赋值而非 inplace `zero_()/copy_()` 到活跃图张量。未触碰 STP 的 `s_old/s_new`、生长块既有 P140 修复路径。

### 步骤3：进图策略（决策见第四节，决策文字直接归档）

### 步骤4：地址端口（RAM 程序状态存储语义）

| 文件:行号 | 改动 |
|---|---|
| `liquid_synapse.py:146-160` | `addr_write(addr, value)`：S_mem 视为线性地址空间，`addr=行索引(out_f 维)`；value=(in_f,) 行向量写第 addr 行；out-of-place clone + 重新赋值；`addr_port_enabled=False` 时空操作 |
| `liquid_synapse.py:162-166` | `addr_read(addr)`：读第 addr 行 (in_f,)，detach+clone；关闭返回 None |

范围克制：**不实现 RISC-V CPU 模拟、不建完整编址体系**——仅最小行索引读写端口。

### 配置化（规则E/P363）

| 文件:行号 | 改动 |
|---|---|
| `configs/model/cognitive/liquid_synapse.yaml:11-14` | perception 段加 `delta_write_enabled: false` / `addr_port_enabled: false` |
| `configs/services/training/unified/unified_training.yaml:1885-1888` | `liquid_synapse_train` 段加 `delta_write_enabled: false` / `addr_port_enabled: false` |

（两开关默认 false=零回归；探针直接构造时显式置 true 以验证能力。）

---

## 三、探针实测数字（真实，非口算；场景=合成小张量 in_f=4/out_f=3，非生产感知链）

探针：`tmp/p987_probe.py`（输出重定向 `tmp/p987_out.txt`）。

### a) delta_write 接线后状态真实写入

向量化 T 循环（B=2,T=5,F=4，delta_beta=0.5）：
- 写入前 `S_mem.norm()` = **0.0**
- 写入后 `S_mem.norm()` = **7.384181**（非零，真实落到注册 buffer）
- 写入后 row0 = `[-2.39776, 3.56284, -0.58828, -1.05659]`
- 写入后 row1 = `[-1.34861, 3.43647, 1.31101, -1.53367]`

逐帧活路径 `LiquidSynapse.forward`：写入前 norm=**0.0** → 写入后 norm=**0.978358**（`delta_write` 不再是零调用者死路径）。

零回归对照（`delta_write_enabled=False`）：T 循环跑完后 `S_mem.norm()` = **0.0**（默认关=零贡献）。

### b) 地址端口读写回环

- reset 后 `(S_mem==0).all()` = **True**
- `addr_write(1, [0.42, -0.17, 0.9, 0.05])` → `addr_read(1)` = **[0.42, -0.17, 0.9, 0.05]**（精确回环，allclose atol=1e-6）
- 未写行 `addr_read(0)` = `[0.0, 0.0, 0.0, 0.0]`（不串写）
- 关闭态 `addr_read(0)` = **None**（空操作语义清晰）

### c) 进图策略不破坏计算图（默认模式）

- `loss=feat.sum(); loss.backward()` **成功**（无 "modified by an inplace operation"）
- `W_base.grad.norm()` = **0.333444**（梯度经突触权重路径正常流动）
- `S_mem.grad` = **None**（梯度不流经状态记忆，TFT-01 语义保持）

---

## 四、步骤3 进图策略决策（直接归档文字）

**决策：基线为默认零回归——新能力默认关、S_mem 不进训练图。**

1. **S_mem 默认不反传是原则正确，而非缺陷（规则 Y / P916 论证）。**
   S_mem 是**程序状态存储（RAM）**，不是可学知识权重。按规则 Y 三维判据：
   - *变更频率*：低——它是跨时间步/跨调用的瞬时状态快照，由确定性 Delta 更新规则推进，不是高频待拟合参数；
   - *错误代价*：高——一旦作为可反传景观权重漂移，多步 T 循环里状态矩阵的梯度会与 W_base 的梯度耦合，历史上已两次触发 P140 类 "modified by an inplace operation"，错不起；
   - *是否需泛化*：不需要——它存的是"当前这一序列跑过什么"的短期工作记忆，不是要跨样本泛化的统计规律。
   低频变更 × 高错误代价 × 无需泛化 → **机械/钢印化**：应作为确定性状态存储 detach/no_grad，**不应作为可学景观权重漂移**。规则给锚（delta_beta/decay 等超参仍配置化、可由训练循环驱动），权重学形的职责在 W_base 等景观参数上，不在 S_mem。

2. **默认交付形态**：S_mem 读写保持 `detach`/`no_grad` 语义（TFT-01 保留）；本轮**未实现**"可导读出"开关（范围克制）。探针 c 已实证默认模式 backward 成功且 `S_mem.grad=None`、`W_base.grad` 正常。

3. **未来反传策略（备忘，本次不实施）**：若未来确需 S_mem 参与学习（例如把短期记忆变成可优化表征），**必须先消除 inplace 更新**——把状态更新改为 out-of-place 计算 + `copy_` 写回安全位置（本轮 `delta_write` 与 T 循环已预先改为 out-of-place 重赋值，即为此铺路），并通过 grad 探针逐案验证 backward 成功、`grad_fn` 正确、不破坏多步循环图；在此之前，任何"让 S_mem 反传"的改动都重蹈 P140。

---

## 五、验证记录

| 验证项 | 结果 |
|---|---|
| `py_compile liquid_synapse.py` | **PASS**（exit 0） |
| 冒烟 `tests/test_smoke.py` 改前 | 685 passed |
| 冒烟 改后 | **685 passed**（数量一致，零回归） |
| 架构审查 改前 | WARNING 14 / ERROR 5 / 总 2148 |
| 架构审查 改后 | **WARNING 14 / ERROR 5 / 总 2148**（无新增 WARNING；本文件 ~500 行 < 1000，未新增长度告警） |
| 探针 a/b/c | 全 PASS（数字见第三节） |

---

## 六、诚实边界（未验证范围）

- 探针为**合成小张量（in_f=4/out_f=3/B=2/T=5）CPU 概念验证**，非生产感知链实测；未跑全量训练、未做长程压力（数百/数千步状态累积稳定性）、未端到端验证真实感知→液态→下游消费链。
- `liquid_synapse_temporal_integrator` 在 `unified_training.yaml:2116` 仍为 `enabled: false`，本轮**未翻生产开关**；能力落地但生产不启用，属"registered/低开"态。
- 未验证 GPU/Arc 130T 上行为（探针在 CPU 跑）；未测 B>1 批聚合 Delta 更新与逐样本记忆语义的差异（当前为共享记忆按批 outer 聚合，是并行近似，非逐样本独立记忆）。
- 未做 RISC-V/完整编址体系（步骤4 范围刻意克制）。
- 配置两开关当前 YAML 写死 false；要在生产开能力需显式翻 true 并复测。
- 未跑 git（按要求禁止）；未删除/重命名/移动任何其他文件。

---

## 七、关联

- 机制源头：`delta_write`（Gated DeltaNet 同构：S·=decay; S+=β·outer(v−S·k)）
- 安全模式参照：`reset()` 重新赋值（:101-107）、生长块 clone+重赋值、MultiTau eval `copy_` 写回
- 规则依据：规则E/P363 配置化、规则L 目录白名单、规则U 文档溯源、规则V 组件不下线、规则X 权重治理、规则W 内存红线、规则Y/P916 机械/景观分层、P140 inplace 事故、P297 验证阶段隔离、TFT-01 状态记忆 detach

---

## 八、生产启用实施记录（2026-11-01 续：接真实链 + 上生产开关）

> 作者：P987 续作子代理；工具：PowerShell + `.venv` python；不编造模型名。本节为追加，前文基线/机制/进图决策不变。

### 8.1 真实链生效路径确认（confirmed）

- 唯一 confirmed 实例化点：`e2e_perception_mixin.py:352`（懒创建 `LiquidSynapseTemporalIntegrator`，宿主 E2ELanguageBridge）。
- 真实调用：`e2e_perception_mixin.py:385` `vec = self._liquid_integrator(spk.to(device))` → **直接走 `LiquidSynapseTemporalIntegrator.forward` 向量化 T 循环**（:416-505），**不**走逐帧 `LiquidSynapseLayer.forward`。
- 故 delta_write 在真实链的生效路径 = **向量化 T 循环批聚合写入**（`liquid_synapse.py:484-494`）；逐帧路径（:244-247）在本感知链不触发。如实登记。
- 接线补齐（关键）：原实例化点 `e2e_perception_mixin.py:352-374` **未透传** `delta_write_enabled`/`addr_port_enabled`，翻 YAML 不会生效。本轮在该构造调用补两行透传（`:375-377`），两开关才真正到达真实装配实例。
- 地址端口**无 forward 自动逻辑**：`addr_write`/`addr_read` 是纯外部方法，翻 true 后 forward 行为零回归（探针实测 feat 仅因记忆融合项变化，非端口副作用），端口经真实装配实例外部调用验证。

### 8.2 真实输入（非合成 randn）

- 输入来源：`data/cache/monitor/monitor_wall.png`（项目内真实截图 960×340，PIL 灰度→resize(16,8) 像素强度）。
- 编码：复刻生产 `_frame_to_features` 展平思路 → `(B=1,T=16,F=8)` 真实像素特征序列（spk mean 0.4126 / std 0.191）。
- 注：`data/checkpoints/p276_tts_test.wav` 文件头 `FF F3` 实为 MP3 非 RIFF，wave 解码失败，弃用改走真实图像。

### 8.3 开关翻转前后实测数字（真实图像输入，同一输入跑两次）

| 指标 | 翻前（write off） | 翻后（write on） |
|---|---|---|
| 配置 `delta_write_enabled` / `addr_port_enabled` | false / false | **true / true** |
| S_mem 写入前 norm | 0.0 | 0.0 |
| S_mem 写入后 norm（run1） | 0.0（零回归） | **0.897961** |
| S_mem run2（reset 后同输入） | 0.0 | **0.897961**（run1==run2 可复现 allclose） |
| feat norm | 0.74526（run1=run2 可复现） | 1.198783（记忆融合项真实贡献） |
| 写入后 S_mem row0 | [0×8] | [-0.32319,-0.21188,-0.18401,-0.25672,-0.20695,-0.2039,-0.23,-0.34785] |
| 地址回环 | off 态 `addr_read(0)`=None | `addr_write(0,[0.42,-0.17,0.9,0.05,0.3,-0.8,0.11,0.0])` → `addr_read(0)` 精确还原；row1 未写 norm=0.0 |

### 8.4 开关翻转前后对比（验证）

- git 现状（只读，翻前记录）：本轮改动文件 = `liquid_synapse.yaml`(+4)、`unified_training.yaml`(+4)、`_P系列索引.md`(+2)、`e2e_perception_mixin.py`(+2 透传)、`liquid_synapse.py`(+101 余)、新增 P987 文档（untracked）。工作区其他 M 文件（consciousness_decision/nociception/emotion/fluid orchestrator/loop_quota_gate/import_health.json 等）为**并行工作预存，非本轮改动**，如实区分。
- 配置新旧值：`liquid_synapse.yaml:12` `delta_write_enabled: false→true`；`:14` `addr_port_enabled: false→true`。
- `py_compile`：`liquid_synapse.py` + `e2e_perception_mixin.py` **PASS**。
- 冒烟 `tests/test_smoke.py`：翻前 685 passed → 翻后 **685 passed**。
- 架构审查：翻前 WARNING 14/ERROR 5/总 2148 → 翻后 **WARNING 14/ERROR 5/总 2148**，无新增。

### 8.5 内存水位记录（规则W，31.43GB 总量，65% 上限=20.43GB）

- 验证前：used 20.21GB / 64.3%（余量 ~0.22GB）。
- 脚本内护栏：`pct>=65%` 则 abort 不加载；本轮两次运行均未触发 abort。
- 验证后：used 19.88GB / **63.3%**，未触 65% 红线。
- 最小可驱动路径：仅实例化 `LiquidSynapseTemporalIntegrator`（confirmed 装配类）+ 真实图像，**未 boot 全量 WholeBrainSystem**（P986 先例余量 0.46GB 即撞卡点，本轮余量更小，强行 boot 必撞）。

### 8.6 边界（本轮未验证范围，追加）

- 未 boot 完整 WholeBrainSystem / E2ELanguageBridge 全实例（内存红线）；未验证服务响应入口（`response.py:150` 不传 perception，感知链不激活——登记不改）。
- 训练面 `unified_training.yaml:2120 enabled:false` **按决策不动**；S_mem 不进训练图（规则 Y），训练实例与感知实例不同宿主/不同配置源/不共享 S_mem。
- 真实输入为单张真实截图经像素展平，非 SpikeTrain 编码器 + 多模态帧序列的完整生产感知链；未验证 NPU/UnifiedAccelCoordinator 视觉编码路径。
- 未验证 GPU/Arc 130T（CPU 跑）；B>1 批聚合为共享记忆近似；未做长程压力（数百步状态累积稳定性）。
- `e2e_perception_mixin.py` 为本轮范围外文件但属"地址端口接入真实装配路径"的必要最小透传接线（任务明示），未改 response.py、未改 unified_training.yaml:2120、未做 git 写操作。

---

## 九、服务入口根因定位（2026-11-01 续2：response.py:150 透传根因——只读定位，按范围克制停下）

> 作者：P987 续2 子代理；方法：只读源码追链（未 boot、未加载大模型）；不编造模型名。
> **本轮结论：根因已 confirmed，但它是"更深装配缺失"而非一行透传可修；按任务范围克制条款如实停下，未做代码修改、未造感知。**

### 9.1 根因定位（confirmed，文件:行，逐层追）

1. **服务对话入口是纯文本签名**：`response.py:73` `def respond(self, user_input: str, train_first: bool=True) -> dict` —— 入参只有 `user_input: str`，**无任何 perception / 视觉 / 音频参数**。
2. **该分支未传 perception**：`response.py:150-152` `_res = _bridge.generate_with_intent(_core, user_input, max_len=32, temperature=0.7)`（P89 E2E bridge 优先路径，L8 回退 SAM 兜底）。
3. **下游本就接受 perception**：`e2e_language_bridge.py:570-579` `generate_with_intent(..., perception: Optional[Dict[str,Any]]=None, ...)`；传 dict 时 `:656-658` 走 `_hud_enhanced_semantic`/`_perception_to_semantic(perception, device)` → `:452 _liquid_temporal_vec(spk, device)` → `e2e_perception_mixin.py:385 self._liquid_integrator(spk)` → P987 的 S_mem T 循环写回。链路本身是通的（第八章已实证 0→0.897961）。
4. **感知链只吃 vision/audio/touch 帧，无 text 编码器**：`e2e_perception_mixin.py:49-56` `_percept_encoders = ModuleDict({"vision":VisualSpikeTrain, "audio":AuditorySpikeTrain, "touch":TouchSpikeTrain})`；`e2e_language_bridge.py:420-461` 逐模态读 `perception[modal]`/`perception[f"{modal}_frame"]`，空则 `feat_list` 空、`:462 return None`。**text 不经过这条感知链**（text 走 token 解码器前缀路径）。
5. **服务入口无活感知帧源**：编排器 `self.system = SelfOrganizingSystem(...)`（`bootstrap_core.py:782`）仅用于 `get_topology()`（`response.py:479`）；grep 整个 evolving orchestrator 无 `current_frame/get_frame/camera/screen_buffer/sensor_gateway` 持帧属性。服务 API 层 `brain.py:273-284` 自建 `perception={"text":vec, "_scene_meta":{... "vision_prompt":"","audio_prompt":"","touch_prompt":"" ...}}` —— **vision/audio/touch 全空，仅 text**。

### 9.2 判定（confirmed）

- 服务响应入口（respond）是**纯文本对话入口**，既不接收、也不持有任何真实 vision/audio/touch 帧。
- P987 液态感知链**只消费真实脉冲帧**，且**没有 text 处理路径**——把 user_input 文本塞进 `perception` dict 会在 `:462` 空转返回 None，不构成真实信号透传（=合成/无效信号冒充，违反诚实边界）。
- **结论：这是"更深装配缺失"——服务响应入口上游根本没有实时传感器管线（摄像头/音频帧采集→服务请求）把真实帧喂进 respond()。** 按任务预设条款「感知链对 text-only perception 无处理路径 → 如实标注并停下」，本轮**不擅自接摄像头、不擅自造感知帧、不塞空 dict 冒充**。

### 9.3 本轮未做的事（如实）

- 未改 `response.py`、未改任何配置、未改 `liquid_synapse.py`。
- 未"翻 true 后传一个 monitor_wall.png 帧"冒充服务入口实测——那是在 respond() 里新接一个屏幕截图采集，属于任务明令禁止的"擅自接摄像头/造感知"，且非服务请求真实携带。
- 未 boot E2ELanguageBridge/CognitiveMatrixCore 单例做真入口 e2e（见 9.4 内存 + 无真实帧可验双重原因）。

### 9.4 内存水位记录（规则W，总量 31.43GB，65% 上限=20.43GB）

- 本轮只读追链，未加载模型/数据，仅系统查询：**used 20.25GB / 64.4%**（余量 ~0.18GB），无 python 残留进程（`PY_PROCS=0`）。
- 注：组织层前置记 67.2%，本轮实测回落至 64.4%；仍处薄余量。护栏 `pct>=65%→abort` 本轮无需触发（未加载）。
- 若未来要做真服务入口 e2e 验证，须先降内存（关其他驻留程序）使余量充足，再 boot bridge 单例。

### 9.5 要关闭根因需补的真实装配（登记，不在本轮范围）

1. 实时传感器管线：摄像头/屏幕采集或音频帧 → 在服务请求或编排器上形成真实 `perception={"vision": ndarray|"audio": ndarray|"touch": ndarray}`。
2. `respond()` 签名扩参（如 `perception: Optional[Dict]=None`）并在 `:150` 透传 `generate_with_intent(..., perception=perception)`。
3. 透传后真入口验证：与第八章同口径，跑两次同帧对比 S_mem run1==run2、地址回环精确、冒烟 685、审计无新增 WARNING。
- 这三步均属"新接传感器源/扩服务接口"，超出本轮"最小透传修复"且触碰范围克制红线，故停下待用户拍板。

### 9.6 边界（本轮未验证）

- 未做真服务入口 e2e（无真实帧源 + 内存薄余量）；未验证 NPU/Arc；未验证 B>1；未做长程压力。
- 训练面 `unified_training.yaml:2120` 仍 `enabled:false`，按规则 Y 不动。
- 本轮零代码改动，故 py_compile/冒烟/架构审查相对第八章基线无变化（685 passed / WARNING14·ERROR5·总2148），无需重跑。


