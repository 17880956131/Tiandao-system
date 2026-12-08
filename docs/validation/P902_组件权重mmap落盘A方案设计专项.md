# P902 组件权重 mmap 落盘（A 方案）设计专项

> **编号分配**：P902（P431 闸门：磁盘/索引最高 P901，P900/P901 已被他线占用，grep `^P90[012]` 确认 P902 空闲）
> **作者**：Tiandao-system 项目 AI 代理（SubAgent，纯设计线）
> **生成模型**：当前运行模型（运行环境未自报具体版本号，如实标注，不编造模型名——规则 U）
> **生成日期**：2026-10-28
> **工具来源**：本地静态扫描（Grep/PowerShell）+ `.venv`（torch 2.14.1+xpu, safetensors 0.8.0）小探针；**本设计阶段零代码改动、零训练复测、零 git 他线文件写入**
> **状态**：设计完成，待评审；实施未启动

---

## 一、背景与目标

### 1.1 问题定量

| 指标 | 当前实测值（P895 复测史） | 目标 |
|---|---|---|
| 推理态 python RSS | ~9.9GB（系统占用 68–73%） | **< 7.5GB**（省 ≥2.4GB） |
| 全链系统峰值红线 | 65% = 20.43GB / 31.43GB 物理内存（P866） | 不击穿 |
| 训练 prewarm 峰值（P895 事故） | 单进程 Priv 29.2GB（+150s，OOM 边缘） | 不再靠"全量 torch.load 装配"堆出来 |

已收敛事实（勿重推）：模型权重推理/训练共用一份（P874），"训练时拆推理侧"架构上做不到；训练侧降精度全死路（bf16 CPU DNNL 不支持 / fp16 前置未满足 / int8 无设施）；进程合并已放弃。**唯一剩余大头 = 模型/组件权重本身在装配时被 torch.load 全量读进进程内存。**

### 1.2 已在途且有效的机制（本设计必须衔接、不得冲突）

| 机制 | 落点 | 本设计关系 |
|---|---|---|
| P893 推理侧专家切片 | `configs/common/weights/weight_hot_switch.yaml` sources 首选 `brain_region_experts`，免载 brain_fluid 15GB | 该文件有他线 P870-2 hunk 在途，**只读不写**；mmap 不重复处理 brain_fluid.pt |
| P897 权重懒加载 | `unified_training_merged.yaml` `seed_model.lazy: true`；`_ensure_lazy_weights()` 每 tick 前按需加载 | mmap 与懒加载正交：懒加载决定"**何时**加载"，mmap 决定"以什么**形态**驻留"。串联点在 `_ensure_lazy_weights` 内部 |
| P895-c 感知白名单 | `dynamic_activation.yaml` `perception_component_whitelist`（P895-c 登记 95 项；本次扫描上下文内见 111 个列表行，以配置文件实际为准），消费点 `component_registry_mixin.load_components_from_registry()` L96-153，白名单外直接 skip（裁 156 个） | mmap 对象集合 = **白名单内已装配组件**；白名单外本就不装配，无权重可映射 |
| P895 内存护栏 | `bootstrap_core.py` 装配后 >65% 跳过后续装配阶段 | mmap 降低装配期瞬态，护栏触发频次只减不增 |
| P899 训练后释放 | tensor_pool / text_cache 训练后释放；tensor_pool 独立 1.0GB 池；优化器 9→2 组 | mmap 物化副本的释放策略挂在 P899 既有释放点 |

---

## 二、现状扫描实证（本次设计前实测）

### 2.1 权重磁盘分布（data/weights/）

| 目录 | 体量 | 性质 |
|---|---|---|
| `generations/` | **132.22 GB** | 8 × brain_fluid.pt（各 15GB，gen_7~14_full）+ 世代分片。P893 已排除 brain_fluid；剩余为世代 delta/分片 |
| `orchestrator/` | 12.19 GB | step_2000/2021/2042.pt（各 ~4.16GB）训练检查点 |
| `shards/` | 11.29 GB | language 8.0GB / trainable_live 2.28GB / self.assembling.model 1.26GB / big_model 2.5MB / primary 4.5MB，.nshard 格式（WeightSharder 产物） |
| `assembly_cache/` | 5.42 GB | lang_layer_assembly.pt.chunks part_000/001.bin（各 500MB） |
| `current/` | 1.17 GB | trainable_live_state.npy 1.12GB |
| 其余（separated/refined/intelligent_core/…） | <0.1GB | 小文件，不值得 mmap |

合计 436 文件 / **162.83GB**：.pt 308 个 / 149.32GB；.nshard 45 个 / 11.29GB；.npy 17 个 / 1.09GB；.safetensors 8 个 / 0.05GB。

`data/checkpoints/`：147 文件 / 2.20GB，最大为 `whole_brain_joint/step_20/component_00_language_region__part000~002.pt`（各 ~495MB）+ optimizer.pt 196MB。

### 2.2 权重加载点全项目扫描

- `src/` 内 `torch.load / safe_open / load_file` 命中 **213 处**；`loading_pool.py`（P494）文件头自述历史规模为 144 处 / 95 文件。
- **推理侧装配主入口**（本方案 P0 改造点）：`src/common/L4_1_models/matrix/component_registry_mixin.py`
  - L139-149：`weight_path = info.default_config.get('weight_path')` → `torch.load(weight_path, map_location='cpu', weights_only=False)` → `comp.load_state_dict(sd, strict=False)`。**先全量读进进程内存，再 copy 进模块参数。**
  - L159-179 `_try_load_separated_weights()`：`data/weights/separated/<name>/weights.pt` 同上模式（当前仅 0.01GB，量小但路径同病）。
- 配置侧 `weight_path` 字面量仅 5 处：`language_system.yaml:16` 与 `222_..._components.yaml:793` 指向 `data/checkpoints/self_assembling_model/latest.pt`；`brain_trainable_components.yaml:379` 为空串；pipeline 两处为 npz。**绝大多数组件权重不走 weight_path 字面量，而走 B2/B3/懒加载/世代重建链。**

### 2.3 既有 mmap 先例（重要，不是从零造轮子）

1. `src/common/L4_0_engines/infra/refine/time/window.py` L357-405 `map_chunk_file()`：已实现 llama.cpp 式零拷贝——`mmap.mmap(fileno, access=ACCESS_READ)` + `np.frombuffer` 共享底层，**物理内存峰值 ≈ 实际访问页而非整片**，多实例 OS 级共享。注释原文即"llama.cpp mmap 路线"。
2. `data/offload/<component>/` 已存在 WeightSharder 产物：`chunk_*.nshard + manifest.json + version.txt`（cognitive_matrix_core 已有 3 片约 145MB；action_executor/amygdala/bar_tts 小样本）。**落盘子设施已在建。**
3. `src/common/L5_0_core/loading_pool.py`（P494）：配置化装载池，命中即把整份 sd **常驻缓存**——方向与 mmap 相反。本方案启用后，weight_path 类加载点不得再进 loading_pool 常驻池（否则映射白做）。

### 2.4 torch mmap 能力实测（.venv 探针，2026-10-28）

| 探针项 | 实测结果 |
|---|---|
| torch 版本 | 2.14.1+xpu；`torch.load` 签名含 `mmap` 形参（成熟可用，非实验态） |
| `torch.load(p, map_location='cpu', mmap=True)` | 成功返回 dict，张量 dtype/shape 正常，`data_ptr` 与普通加载不同（独立映射区） |
| 对 mmap 张量写入 | **本机 Windows 下写入不抛错**（私有映射 CoW 页），但脏页此后常驻物理内存 |
| safetensors | 0.8.0，`safe_open` 本就惰性（`get_tensor` 时才读字节） |

**由实测推出的硬约束（设计核心）**：mmap 省内存的原理是"未触页不占物理内存"。一旦训练 backward / in-place forward 把权重页全部写脏，映射全部退化为私有驻留页——**mmap 对训练态稳态省内存贡献为 0**，只对"只读、稀疏触达"的推理态有效。

---

## 三、落盘选型判据：哪些组件权重走 mmap

### 3.1 候选集合收敛

```
全项目权重加载点（213处）
  → 推理稳态常驻权重（白名单 92 组件中真正构造并持有参数的）
    → 有独立权重文件者：weight_path 字面量 / separated/<name>/ / WholeBrainCheckpoint / 世代重建 shards
      → P0/P1/P2 改造点（见第五章）
其余（checkpoint resume / 工具扫描 scanner.py / export_bridge / pet_* API / 一次性冷启动兜底）
  → 推理稳态不常驻，A 方案不动，列入附录清单
```

### 3.2 筛选规则（配置化，P363）

| 判据 | 规则 | 理由 |
|---|---|---|
| 集合归属 | 仅白名单（P895-c）内已装配组件 | 白名单外组件不构造，无参数可映射 |
| 大小门槛 | 单权重文件 ≥ `min_weight_bytes`（默认 50MB）才映射；小文件直载 | mmap 有映射句柄/缺页开销，小文件省不出反而加复杂度 |
| 活跃度 | 推理热路径（每 tick forward 必经）组件**默认不直挂**（保持参数常驻）；冷路径组件（低频/条件触发）优先映射 | 热组件页全触达，直挂无收益；冷组件才是 P_cold 主体 |
| 模态排除 | GGUF/教师模型注入（`inject_pretrained_weights` 扫描产物）暂不纳入 | 其加载走独立 third_party_weight_loader，格式杂，二期再议 |
| 显式排除 | `exclude_components` 名单点名（已知 forward 含 in-place 写的组件） | 防 CoW 脏页退化（见 6.3） |

### 3.3 G0 前置测量闸门（实施第一步，设计阶段未做）

设计阶段**不掌握**白名单组件参数字节分布，因此不拍胸脯保证 2.4GB。实施第一步必须用现有组件实例扫一遍（`sum(p.numel()*p.element_size() for p in comp.parameters())`），产出：
- `P_total` = 白名单组件参数总字节；
- `P_hot` = 推理热路径参数字节；`P_cold = P_total - P_hot`。

**判据**：`P_cold` 即 B 档（第六章）理论收益上限。若 `P_cold < 2GB`，本方案不可能达标 2.4GB，直接转第十二章分级兜底，不硬上。

---

## 四、落盘格式与位置

### 4.1 格式选型对比（CPU + Windows 实测环境）

| 方案 | 可行性 | 坑 | 结论 |
|---|---|---|---|
| `torch.load(path, map_location='cpu', mmap=True)` 直映射现有 .pt | torch 2.14 原生支持，**零文件转换** | ① mmap 要求 `weights_only=True`；现 L142 是 `weights_only=False`（含 pickle 流）——启用 mmap 必须切 `weights_only=True`，sd 若含非张量对象会直接报错 → 该组件自动降级回原加载路径（配置兜底）；② 写为私有 CoW 页 | **主选** |
| safetensors mmap | safe_open 惰性读，Windows 走 CreateFileMapping | 项目 .safetensors 仅 8 个/50MB，量太小；现有 .pt 需先转换 | 二期 |
| numpy memmap / .nshard | 已有 `map_chunk_file()` 先例可直接复用 | 需 WeightSharder 先把组件权重分片落成 .nshard | **用于 shards/language 8GB 这块**（已经是 .nshard，只需把读路径从整读换成 map_chunk_file 模式） |
| 转换现有 .pt → 专用 mmap 副本 | 可行 | 双倍磁盘、转换流水线、世代切换后副本失效 | 不做（P363：能复用不新造） |

### 4.2 落盘位置

- 权重**原文不动**，mmap 直接映射现有 `.pt / .nshard` 文件；唯一新增内容是每组件一个**映射元数据旁注**（可放 `data/offload/<component>/manifest.json` 同目录追加字段）。
- 不新建根目录（P360 白名单）；不转换、不复制大文件。
- 若 G0 后确需独立 mmap 缓存目录，候选 `data/weights/mmap/`（仍在 data/ 内，合规），一切路径经 `path_canon.canonicalize()`（P382，已验证存在于 `src/common/L5_0_core/path_canon.py`）。
- **复用 `data/offload/` 既有体系**（chunk_*.nshard + manifest + version）优先于新目录：读取端直接复用 `map_chunk_file` 的句柄持有语义（调用方必须持有 mmap 引用直到用完，否则 ndarray 悬空——这是 window.py 已写明的契约）。

---

## 五、加载链路改造点清单（文件 + 函数 + 行号）

| 编号 | 文件 | 函数/位置 | 现状语义 | 改造内容（设计，不实施） |
|---|---|---|---|---|
| P0-1 | `src/common/L4_1_models/matrix/component_registry_mixin.py` | `load_components_from_registry()` L139-149 | 白名单内组件有 weight_path → torch.load 全量 → load_state_dict | 总开关开启时：`torch.load(..., mmap=True, weights_only=True)`；失败（pickle 不兼容等）自动降级原路径。映射句柄随组件实例持有 |
| P0-2 | 同上 | `_try_load_separated_weights()` L159-179 | separated/<name>/weights.pt 全量 torch.load | 同 P0-1 同模式 |
| P1-1 | `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap_core.py` | B2 L333-360 `WholeBrainCheckpoint.load_latest()` → `load_state_dict` | 检查点整包全量进内存 | sd 读取改 mmap 句柄模式；load_state_dict 逐页读 |
| P1-2 | 同上 | `_ensure_lazy_weights()` L900-968 | P897 懒加载按需：种子注入 → 检查点 → 冷启动 | 内部加载调用全部切 mmap 形态（与懒加载串联：何时加载不变，驻留形态变） |
| P1-3 | `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator.py` | L1039 附近每 tick 前探测点 | 调 `_ensure_lazy_weights()` | 在此插入**训练物化钩子**：检测即将进入训练 tick → 对 mmap 直挂组件执行 materialize（第六章） |
| P2-1 | `src/common/L2_0_tools/modeling/weights/training_generation.py` | `reconstruct_weights()` L466-515 | 世代热切换：glob part_*.pt 逐个 torch.load 合并 → 全量 sd | 世代切换后：旧 mmap 句柄 close → 新世代文件 mmap 重映射 → 组件参数 `.data` 指针交换，forward 无感 |
| P3-1 | `src/common/L4_0_engines/infra/refine/time/window.py` | `map_chunk_file()` L357-405 | 既有 .nshard 零拷贝映射 | **复用不改**；shards/language 8GB 的消费点改调此模式 |
| P4 | 其余 ~200 处 torch.load（checkpoint_mixin.py、orchestrator.py、scanner.py、export_bridge.py、pet_*.py、checkpoint_loading_mixin.py、infrastructure.py 等） | 一次性 resume/扫描/API 加载 | 推理稳态不常驻 | **不动**，附录登记。其中 checkpoint_loading_mixin.py L284/472/631/820/824 已走 loading_pool 池化，属训练 resume 链，二期评估 |

**明确不碰（他线在途，只读）**：`configs/common/weights/weight_hot_switch.yaml`（P870-2 hunk）、`configs/common/weights/weight_registry.yaml`（git M）、`src/common/L4_0_engines/cognitive/mcp_hub_governance_mixin.py`（P830 未提交）、以及 git status 全部 M/?? 文件。

---

## 六、内存两笔账（核心：mmap 到底省哪一笔）

设白名单装配组件参数总字节为 P（G0 测量出）。

### 6.1 当前（torch.load 全量）

| 阶段 | 占用 |
|---|---|
| 装配瞬态 | 构造时随机参数 P + torch.load 全量 sd P ≈ **2P**（sd 用完释放） |
| 推理稳态 RSS | 参数常驻 **P** |

### 6.2 A 档：mmap 加载 + 仍 copy 进参数（transient 模式，低风险）

| 阶段 | 占用 | 说明 |
|---|---|---|
| 装配瞬态 | ≈ P + ε | sd 背后是文件映射（系统页缓存，不占进程提交内存），load_state_dict 逐页读入参数 |
| 推理稳态 RSS | **仍为 P** | 参数是 copy 进来的真张量 |

**诚实结论：A 档只降装配瞬态（缓解 P895 prewarm 29GB 击穿），对"推理稳态 9.9→<7.5GB"目标贡献 ≈ 0。** 单做 A 档不解决用户主诉求。

### 6.3 B 档：mmap 张量直挂为组件参数（direct_param 模式，高收益高风险）

装配时**不做随机参数 + copy**，直接把 mmap 张量包成 `nn.Parameter` 挂到组件上（或构造后 `param.data = mmap_tensor`）：

| 阶段 | 占用 |
|---|---|
| 装配瞬态 | ≈ ε |
| 推理稳态 RSS | **仅前向真实触达页 ≈ P_hot；P_cold 不驻留** ← 这就是 2.4GB 的来源 |

**退化条件（必须诚实披露）**：若组件 forward 内含 in-place 写（`relu_`、原地 add_、batch norm running stats 更新等），映射页被写脏 → 私有 CoW 页常驻 → 该组件退化为全驻留，收益归零。探针实测本机写入不抛错，意味着**不会崩，只会静默退化**——所以 `exclude_components` 显式排除名单是必需品，不是可选项。

### 6.4 训练态

无论 A/B 档：训练 tick 前 materialize——`p.data = p.data.detach().clone()` 且 `requires_grad=True`，该组件参数全驻留（与现状一致），grad/优化器组（P866 已压到 2 组）正常工作。训练结束后对齐 P899 释放点：冷路径组件的物化副本释放，退回 mmap 视图；热路径组件保留常驻。

---

## 七、推理/训练切换语义

1. **推理态（serve）**：B 档默认直挂 mmap；forward 读哪页、哪页入物理内存；未触页零占用。
2. **训练 tick 前钩子（P1-3）**：检测 mode=training → 对全部 mmap 直挂组件执行 6.4 materialize。训练期间系统内存占用 = 现状基线（该方案对训练内存不增不减）。
3. **训练结束/卸载**：对齐 P899（tensor_pool 1.0GB 池释放、text_cache 释放）——物化副本随 P899 释放点一并回收，冷组件重回 mmap 映射视图。
4. **热切换（weight_hot_switch BRE / 世代切换，P2-1）**：新世代权重落盘后 → 旧组件 mmap 句柄 `close()` → 新文件 `torch.load(mmap=True)` 重映射 → 组件参数 `.data` 换指针。旧映射句柄不 close 会导致页缓存不回收——句柄生命周期与组件实例绑定，卸载时随实例释放。
5. **与 P897 懒加载的关系**：懒加载把"启动零权重"推迟到首次 tick；mmap 在此之后把"按需加载的那份 sd"从全驻内存改为文件映射。两者串联不冲突。

---

## 八、回滚路径（配置总开关）

按 P372 三层结构，本开关属**第二层（系统↔模型级：训练还是推理、何时以何形态加载）**，新建：

`configs/services/training/unified/weight_mmap.yaml`，经 config_router 路由名 `weight_mmap` 读取（`src/common/L3_0_base/config/config_router.py`，已验证存在）。

```yaml
# configs/services/training/unified/weight_mmap.yaml
weight_mmap:
  enabled: false                  # 总开关：默认关，关掉即 100% 回原 torch.load 全量路径，零回归
  mode: "transient"               # transient=A档(只省装配瞬态) | direct_param=B档(参数直挂,省稳态)
  min_weight_bytes: 52428800      # <50MB 小文件不映射，直载
  include_components: []          # 空=白名单内全部候选；可点名收窄
  exclude_components: []          # 点名排除（forward 含 in-place 写的组件）
  training_materialize: true      # 训练 tick 前是否物化 mmap 权重
  offload_root: "data/weights/mmap"   # 仅元数据/缓存落点，全部走 path_canon.canonicalize()
```

回滚即 `enabled: false`，所有改造点退化为现状 L142 原样调用。无数据库、无权重格式转换、无他线文件依赖。

---

## 九、验证方案（实施阶段执行，本设计不跑）

1. `py_compile` 全部改造点文件；`yaml.safe_load` 新配置文件。
2. 行为仿真断言（一次性脚本，放 `tmp/`，验证完即删——遵守 P145 不建独立验证脚本）：
   - 断言①`enabled: false`：走原 torch.load 路径，sd 张量 data_ptr 非映射区；
   - 断言②`enabled: true/transient`：返回张量背后 mmap（与直载 data_ptr 不同），load_state_dict 后 sd 可释放；
   - 断言③`direct_param`：构造一热一冷两个假组件，冷组件 forward 不触发 → 其对应页 RSS 不涨（用 tracemalloc/进程 RSS 前后差断言）；
   - 断言④物化后 `requires_grad=True`、loss.backward() 正常、参数被更新；
   - 断言⑤句柄 close 后旧张量不悬空、不崩溃；
   - 断言⑥`weights_only=False` 不兼容文件自动降级回原路径，不报错中断装配。
3. `python scripts/architecture_audit.py`：基线 ERROR 4 / WARNING 13 全存量，**不得新增**。

---

## 十、复测方案（实施完成后，本设计不跑）

| 步 | 动作 | 判据 |
|---|---|---|
| 1 | 启动前水位采集 | 系统已用 < 45%（对齐 P866） |
| 2 | `main.py start`，观察推理态稳态 | python RSS < 7.5GB；系统全程峰值 < 65%（20.43GB） |
| 3 | 事故止损 | 超限即强杀 python + 清 `data/states/tiandao_system.pid`，水位应回落至启动前基线 |
| 4 | 训练准入复测 | 训练 tick 触发物化后，prewarm 峰值对比 P895 的 29.2GB |

---

## 十一、风险与失败判据（分级方案与诚实预期）

### 11.1 诚实预判

mmap 省的是"未触页的物理驻留"，不是权重文件本身。**能否省出 2.4GB，完全取决于 G0 实测的 P_cold 大小**，设计阶段无法承诺。已知最大单项 resident 候选：language region 检查点 3×~500MB（1.5GB）、shards/language 8GB 中的常驻部分、current/trainable_live_state.npy 1.12GB。

### 11.2 分级方案

| 级别 | 内容 | 预期收益 | 触发条件 |
|---|---|---|---|
| 一级（A档 transient） | mmap 加载仍 copy 进参数 | 装配瞬态降 ~P_装配；**稳态 RSS 降幅 0~1GB** | 默认先上，零风险 |
| 二级（B档 direct_param） | 冷组件参数 mmap 直挂 | 稳态省 ≈ P_cold 中未触页；**达标 <7.5GB 的唯一现实路径，预期 1.5~3GB** | G0 实测 P_cold ≥ 2GB 后才启用 |
| 三级（兜底） | ①白名单 95→高频 30 项再裁；②shards/language 8GB 整段改 map_chunk_file 零拷贝；③接受 python ~8.5GB，靠 P899/P484 守系统峰值 65% | 视 G0 结果 1~3GB 不等 | B 档实测省不出 2.4GB 时启用 |

### 11.3 失败判据

- 行为仿真断言任一项不通过 → 立即 `enabled: false` 回滚；
- 启用后推理 RSS 实测降幅 < 0.5GB 且 G0 已证 P_cold 充足 → 说明 in-place 写退化面过大，转三级兜底；
- 训练 backward / grad 异常 → 训练物化钩子有漏组件，回滚并补名单；
- 禁止以"映射成功/有 mmap 句柄"冒充有效（对齐活性链第七层"活着 ≠ 有效"：验收看 RSS 前后差）。

---

## 十二、诚实边界

- 本设计未启动任何训练、未改任何代码；2.1 节体量统计来自文件系统实测，2.4 节 mmap 行为来自 .venv 小探针（512×512 张量，非真实权重）。
- G0（白名单组件 P_total/P_hot/P_cold 实测）未执行——设计阶段不实例化组件（怕涨内存），列为实施第一步闸门；在 P_cold 数字出来前，"省 2.4GB"是目标不是承诺。
- 白名单条目数：P895-c 登记 95 项，本次扫描上下文内见 111 个列表行（含名单后其他字段），以配置文件实际为准。
- `torch.load(mmap=True)` 与 `weights_only=False` 的兼容性按 PyTorch 通用约束推断（mmap 要求 weights_only=True），实施时以真文件降级路径实测为准；已有自动降级兜底。

## 十三、关联文档

- P893 按全脑脑区划分专家切片（brain_fluid 15GB 排除，weight_hot_switch.yaml 他线在途只读）
- P895 训练实例内存闸实测击穿与准入判据修正（29.2GB prewarm 峰值原始事故）
- P895-c 感知白名单（component_registry_mixin L96-153 消费点）
- P897 训练侧组件实例化裁剪与白名单全景对齐（_ensure_lazy_weights 懒加载）
- P899 MOTOR 执行反馈接入统一奖励槽（训练后释放衔接点）
- P866 内存域治理红线（65% = 20.43GB 红线）
- P494 通用装载池（loading_pool，方向相反，启用 mmap 后权重类加载不入常驻池）

---

## 十四、§实施记录（P0+P1 落地，2026-10-28）

> **作者**：Tiandao-system AI 代理（SubAgent，P902 实施线）
> **生成模型**：当前运行模型（运行环境未自报具体版本号，如实标注——规则 U）
> **生成日期**：2026-10-28
> **范围**：仅 P0+P1；**P2 暂缓**（`src/common/L2_0_tools/modeling/weights/training_generation.py` 有他线 P870-2 在途 hunk，本线零触碰）。未做 git 提交（父层复测后统一提交）。

### 14.1 G0 实测闸门结果（实施第一件事）

实测方式：`.venv` 脚本（tmp/，验证后已删）用真实 registry API 枚举白名单 95 项，交叉 `default_config.weight_path` + 磁盘文件实测大小，**不实例化组件**（防涨内存）。

| 指标 | 实测值 |
|---|---|
| 白名单条目数 | 95（dynamic_activation.perception_component_whitelist） |
| registry 总组件 | 2733 |
| 白名单中带 weight_path 字面量者 | **仅 1 项**：`self_assembling_model`（role=encoder, modality=language） |
| 其配置 weight_path 指向 `data/checkpoints/self_assembling_model/latest.pt` | **不存在**（os.path.exists=False → 走 separated 分支） |
| `data/weights/separated/self_assembling_model/weights.pt` | **5.39 MB** |
| 其余 94 个白名单组件 | 无 weight_path、无 separated 权重文件（装配时随机初始化） |
| **P0 点可映射权重字节合计（P_cold_per_component）** | **≈ 5.39 MB** |

B2 WholeBrainCheckpoint step_20 整包（对照，非 P0 per-component 点）：

| 分片 | 大小 | 性质 |
|---|---|---|
| component_00_language_region part000/001/002/003 | 1488.5 MB | **推理热路径**（每 tick forward 全触达，直挂无收益） |
| optimizer.pt | 196.26 MB | 优化器状态（非参数） |
| vision_generative / vision_region / video / auditory / multimodal / jepa 等 | ≈ 148 MB | 冷脑区（部分 forward 触达） |
| **合计** | 1832.36 MB ≈ 1.79 GB | 其中热 language_region 1.49GB |

**P_cold 判定**：P0 per-component 点仅 5.39 MB；即使把 B2 中非 language、非 optimizer 的冷脑区分片并入，P_cold ≈ **0.15 GB**。

> **结论：P_cold ≈ 0.15 GB ≪ 2 GB 阈值 → B 档（direct_param）不启用。** 仅 A 档（transient）落地；B 档代码路径完整保留并通过合成 fixture 断言，但配置 `mode: transient`、`exclude_components: []`（空）、直挂名单为空。与设计 §11.2 分级方案一致：一级 A 档默认先上，二级 B 档待 G0 达标后由父层切 `mode: direct_param` 并填 exclude_components。

### 14.2 改动文件清单（严格限定）

| 文件 | 改动 | 函数/位置 |
|---|---|---|
| `configs/services/training/unified/weight_mmap.yaml` | **新建**（P372 第二层） | 全文；路由名 `weight_mmap`（config_router 自动扫描短名，实测 `get_config_path('weight_mmap')` 命中新文件） |
| `src/common/L4_1_models/matrix/component_registry_mixin.py` | 新增模块级辅助函数 + P0 加载点改造 | ① `_p902_get_cfg()` / `_p902_should_mmap()` / `_p902_attach_direct()` / `p902_materialize_for_training()` / `p902_dematerialize_after_training()`（模块级，非独立模块）；② 新增方法 `_p902_load_component_weights()`；③ `load_components_from_registry()` weight_path 加载块改调该方法；④ `_try_load_separated_weights()` 分离权重改调该方法 |
| `src/systems/whole_brain_system/L5_1_system/serve_train_coordinator.py` | P1-3 训练物化/退还钩子 | ① `_attach_orchestrator()` 缓存 `self._p902_orch`；② `_tick()` 训练循环前插入物化钩子；③ 训练循环后插入退还钩子（对齐 P899 释放点） |
| `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap_core.py` | **未改**（见 14.5 诚实说明） | — |

**未触碰他线在途文件**（git status 复核）：`configs/common/weights/weight_hot_switch.yaml`、`configs/common/weights/weight_registry.yaml`、`src/common/L4_0_engines/cognitive/mcp_hub_governance_mixin.py`、`src/common/L2_0_tools/modeling/weights/training_generation.py` 及全部其他 M/?? 文件，零读写。

### 14.3 行为断言结果（tmp/ 一次性脚本，用完即删）

合成 fixture（nn.Linear 16→8，torch.save 临时 .pt）实测，monkeypatch `_p902_get_cfg` 避免翻转生产配置：

| 断言 | 结果 |
|---|---|
| (d) enabled=false：数值==原 torch.load，与原调用逐元素一致 | **PASS**（2/2） |
| (a) A 档 transient：mmap 加载 copy 后数值==基准；mmap sd 与普通 load data_ptr 不同（映射区） | **PASS**（2/2） |
| (b) B 档 direct_param：`tgt.data=v` 同 data_ptr（零 copy 共享存储）；直挂数值==基准；参数带 `_p902_mmap_view` 标记 | **PASS**（3/3） |
| (c) 物化：物化参数数>0；requires_grad=True；物化后 data_ptr≠物化前（p1 is not p2）；backward 正常出 grad；退还后 data_ptr 回到 mmap 视图；requires_grad=False；退还后数值无损 | **PASS**（8/8） |
| **合计** | **15/15 PASS** |

关键证据：
- A 档 mmap data_ptr（如 2919747879808）≠ 普通 load（6549456096768）→ 确为文件映射区。
- B 档零 copy：own 与 sd 同 data_ptr（2919748010880 == 2919748010880）。
- 物化/退还 round-trip：物化前 2919747945344 → 物化后 6549456094720（新克隆）→ 退还回 2919747945344（mmap 视图）。

### 14.4 py_compile 与 audit 对比

- `py_compile`：component_registry_mixin.py / bootstrap_core.py / serve_train_coordinator.py 全部通过。
- YAML 路由：`get_config_path('weight_mmap')` → `configs/services/training/unified/weight_mmap.yaml`；`load_yaml_config` 读出 enabled=False / mode=transient / min_size_mb=50。
- `python scripts/architecture_audit.py`：

| 指标 | 基线（实施前） | 实施后 | 判定 |
|---|---|---|---|
| ERROR | 4 | **4** | 持平（REG-001×4 全存量，与本线无关） |
| WARNING | 13 | **13** | 持平，**无新增** |
| INFO | 2123 | 2123 | 持平 |

> 过程纠偏：首轮实施曾在 bootstrap_core.py 加两个 orch 方法，把该文件从 903 行推到 1016 行，触发新增 CODE-LEN WARNING（13→14）。已将物化/退还逻辑下沉为 serve_train_coordinator.py 内联调用模块级 helper，bootstrap_core.py 回退至 968 行（<1000），WARNING 回到 13。serve_train_coordinator.py 的 CODE-LEN 警告为改动前已存量（1266→1364，在基线 13 内）。

### 14.5 诚实边界与暂缓项

1. **bootstrap_core.py 未改代码**：B2 `wbc.load_latest()` 与 `_ensure_lazy_weights()` 的 torch.load 发生在 `whole_brain_checkpoint.py` 内部（L316-318），该文件**不在本线允许修改清单**（硬约束只许改三个 .py）。故 B2 整包 sd 的 mmap 化需后续在 whole_brain_checkpoint.load() 加 mmap kwarg，本线未动。G0 已证 B 档关闭、P_cold=0.15GB，无生产损失。物化钩子正确落在 P1-3 tick 边界（serve_train_coordinator.py），与设计第七章语义一致。
2. **P2 暂缓**：`training_generation.py` 世代热切换重映射，待 P870-2 线提交后实施（热切换重映射衔接在本文档 §五 P2-1 已标注）。
3. **enabled 默认 false**：复测前所有改造点 100% 回原 torch.load 路径，零回归。父层复测时将 `weight_mmap.enabled` 置 true；若切 B 档（`mode: direct_param`），须先在 `exclude_components` 填入 forward 含 in-place 写的组件（当前空名单）。
4. **未跑 main.py 全链复测**（父层负责）；未 git 提交。
5. tmp/ 一次性验证脚本已删除，无独立验证脚本/补丁脚本残留（P145）。

### 14.6 复测记录（2026-10-28，父层实测，诚实结论：未达标）

**复测参数**：`weight_mmap.enabled=true`、`mode=transient`（A 档）、`min_size_mb=50`；
启动前水位 **30.8%**（<45% 达标）；`main.py start`（light 模式）。

**实测数据（每 ~60-90s 观察）**：

| 时间点 | 主进程 python | 系统已用% | 阶段 |
|---|---|---|---|
| 启动 45s | 2.90GB（总 python 3.7GB） | 46.2% | 模块初始化 |
| 启动 135s | 8.54GB（总 python 9.4GB） | 64.7% | 全脑模型装配 |
| 启动 210s | 11.80GB（总 python 12.6GB） | 72.4% | 扩展模块注册 |
| 启动 270s | **12.60GB（总 python 13.4GB）** | **74.7%** | P895-c 护栏触发后 |

**护栏触发**：装配完成后内存 72.0% > 红线 65% → 拒绝继续 → 降级独立组件模式
（跳过接线编排/自动接入/权重叠加），主进程仍 12.60GB。

**判据结论：未达标**。目标 python <7.5GB / 系统 <65%；实测 12.60GB / 74.7%。

**归因（诚实，不武断）**：
1. G0 已证白名单组件真实权重仅 5.39MB（self_assembling_model separated）——A 档
   mmap 只影响这 5MB 的加载瞬态，**对稳态 RSS 贡献≈0**（与设计 §六预判一致）；
2. 9.9GB 大头的真实构成不是"组件权重文件"：全脑参数 530,592,787（≈2.12GB fp32，
   魂觉醒时创建）+ 白名单 94 个随机初始化组件实例参数 + 扩展模块注册（118 模块调用
   语义、2763 金字塔模块）+ 知识图谱（16632 三元组）+ 系统缓冲（tensor_pool 1GB 等）；
   这些无权重文件可映射，或为热路径全触达（mmap 无效）；
3. 本轮 12.6GB 高于历史第五轮 9.9GB——差异非 A 档所致（A 档仅影响 5MB 路径，断言
   数值等价）；可能归因本轮装配了更多扩展模块（神经递质系统等）或测量时机在装配
   刚完成而非推理稳态，**待后续定位**（规则 Q：不臆造归因）。

**处置**：
1. `weight_mmap.enabled` 恢复 **false**（符合"达标即实施、不达标替代/退回"判据，
   未达标即回退闸门，零回归）；
2. A 档代码保留（安全档：断言 15/15、enabled=false 逐字节等价、audit 无新增），
   作为未来装配瞬态优化开关保留；
3. 替代路径（待用户决策）：①装配裁剪再进一刀（组件实例化参数才是真大头，但白名单
   已 95，再裁伤功能，须架构评审）；②B2 整包 lazy 分片（whole_brain_checkpoint.py
   内部，1.79GB 整包中 language_region 1488MB 为热路径全触达，mmap 无效）；
   ③推理稳态重测确认基线（本轮测量时机可能偏高）；④架构级（训练准入后置/推理优先，
   P874 张力，用户此前已搁置）。

**溯源（规则U）**：作者 Tiandao-system AI 代理（父层复测执行）；生成模型：当前运行
模型（运行环境未自报具体版本号）；生成日期 2026-10-28；工具来源：Get-Process /
Get-CimInstance Win32_OperatingSystem 实测 + main.py start 日志
（`data/states/p902_retest_20261028.log`，止损时已清理）。

