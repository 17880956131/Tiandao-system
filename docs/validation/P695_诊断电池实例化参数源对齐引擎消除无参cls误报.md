# P695 表示几何诊断电池实例化参数源对齐——消除无参 cls() 与引擎 cls(**params) 的表达力误报

> **状态**：已完成（runner `scripts/geometry_diagnose.py` 实例化参数源三级对齐引擎 + inspect 签名过滤/回退安全 + 7 组件误报归因实证 + 31→32 可诊断零退化 + 同种子双跑幂等 + pytest 656 过 + 审计零新增 + pre-commit Passed）
> **侧别**：系统侧
> **类型**：专项治理
> **作者**：豆包 Doubao · 子智能体 s_000EtCA96xs
> **生成方式**：AI 生成
> **生成模型**：豆包（版本不可见）
> **复核**：已独立复核（增强前后 CSV 逐行对比：31→32 可诊断、退化数 0、改善=jepa_world_model；固定种子 20261012 双跑逐值一致 0 差异；7 目标组件参数源审计全留痕；pytest 656 passed；架构审查 0 新增 WARNING；pre-commit 全 Passed）
> **生成日期**：2026-10-13
> **工具来源**：豆包

> 项目根：C:\Users\17880\Desktop\Tiandao-system
> 编号：`scripts/allocate_p_number.py --next` 实测输出 **695**（P694 已提交占用，如实顺延）。
> 关联：runner `scripts/geometry_diagnose.py`（P667 正式化、P689 两段式解析）、引擎基准 `src/common/L2_0_tools/config/brain_region_loader.py:230-235`（`params=dict(config.get('params',{})); cls(**params)`）、P145（禁独立模块/训练器/补丁脚本，scripts/ 工具脚本合规）、P363（配置化优先）、P596（module_registry 真源分片）、P693（5 组件无 brain_regions yaml=__init__ 默认真源）、P694（7 组件 router 已对齐实证）、规则 Q（诚实与独立判断）、规则 U（文档溯源标注）。

---

## 一、本轮问题定位（诊断电池实例化与引擎不一致）

P694 已实证：7 个"router 已对齐"组件（neuro_vae/XFM/knowledge_transfer_engine/lif_neuron_array/adaptive_lif/hybrid_vla/mind_map）的诊断 shape 报错，根因是**诊断电池绕过 `component_io_router` 直喂 [B,64]**，而真实引擎经 router pad/crop 到组件首 Linear 期望维（32768/256/512/100）。

但本轮另发现一个**独立的诊断表达力缺陷**：runner 在 `geometry_diagnose.py` 实例化组件时一律用**无参 `cls()`**（原 :253），与真实引擎 `brain_region_loader._instantiate_one` 的 **`cls(**brain_regions_yaml.params)`** 不一致。后果：

- **有 brain_regions yaml params 的组件**（如 `jepa_world_model`：yaml `visual_dim=128`），诊断电池却用 `cls()` 走 `__init__` 默认（JEPAConfig 默认 512），实例化出**与引擎不同形状**的组件 → 喂 [B,128] 也对不上 512 → 报假 shape 错。
- **有 module_registry `default_params` 的组件**（amygdala/hippocampus 等）同理可能未按声明参数实例化。
- 无任何参数源的组件（7 目标组件 + 多数），`cls()` 本就是 P693 实证真源，实例化无错配——其 shape 错纯属喂入侧 router 假象。

**本轮目标**：把 runner 实例化参数源对齐引擎逻辑，让有参数源的组件实例化形状与引擎一致（消除假错），同时如实审计每个组件实际用了哪级参数源（CSV 新列），并保证原可诊断基线零退化。

---

## 二、增强 diff（参数源三级优先级 + 安全回退）

**唯一代码改动文件**：`scripts/geometry_diagnose.py`（git 干净可写，本轮唯一）。`try_capture` 单张量电池逻辑**未改动**；`component_io_router.py`、brain_regions/*.yaml（只读为参数源）、他线在途文件**全部未碰**。

### 2.1 参数源三级优先级（与 brain_region_loader `cls(**params)` 对齐）

| 优先级 | 源 | 取参 | 说明 |
|--------|-----|------|------|
| ① | `brain_regions/*.yaml` 的 `params:` 段 | 按 `component.module_id` 索引 → `cls(**params)` | =引擎真实实例化路径（最优先） |
| ② | `module_registry` 分片条目 `default_params`/`params` | 按 `module_id`+aliases 索引 → `cls(**params)` | 无 brain_regions yaml 时的真源 |
| ③ | 无任何参数源 | 无参 `cls()`（`__init__` 默认） | =P693 实证真源 |

新增三个函数：
- `load_brain_region_params_map()`：扫 brain_regions/*.yaml，构建 `module_id -> params`（跳过 `_index.yaml`，first-wins）。
- `load_registry_default_params_map()`：扫 module_registry 全分片，构建 `id(含 aliases) -> default_params/params`。
- `resolve_param_source(cid, ...)` + `instantiate_with_params(cls, cid, ...)`：按 ①②③ 取参并实例化。

### 2.2 安全机制（规则 Q 诚实 + 基线零退化）

- **inspect 签名过滤** `_filter_to_init_params()`：按 `cls.__init__` 签名只传构造器真正接受的键，剔除嵌套 dict/未知 kwarg（如 four_head 的 `vocab_compact`/`generation_distill` 不能直接当 `__init__` kwarg）；含 `**kwargs` 则全透传。
- **回退安全**：过滤后为空（参数键全部不被接受）或构造器 `TypeError` → 如实回退无参 `cls()`，`param_source` 标注 `->no_matching_kwargs(init_default)` 或 `->typeerror_fallback(init_default)`，**不硬凑不伪造**。
- **强制缺参如实标注**：若构造器有强制参数且三级源都拿不到（如 hermes/lif_neuron/ppo/mixture_of_experts），`cls()` 抛缺参错，`param_source` 已前置写入（init_default/registry_default_params），reason 列记"实例化失败: missing required"——不猜参数、不编造。

### 2.3 CSV 兼容性

新增 `param_source` 列**追加为最末列（第 13 列）**，前 12 列（component/region/layer/mode/entropy/.../status/reason）位置与含义不变，按位置读取既有 CSV 消费方不受影响。

---

## 三、7 目标组件前后对比（核心实证）

CPU（`CUDA_VISIBLE_DEVICES=''` / `TIANDAO_NO_GPU=1`），固定种子 20261012。

| 组件 | 增强前 | 增强后 | param_source | 判定 |
|------|--------|--------|--------------|------|
| `common_L4_1_models_neuro_vae` | undiagnosable `mat1(8x64 vs 32768x2048)` | undiagnosable `mat1(8x64 vs 32768x2048)` | `init_default` | 无参数源，实例化=引擎真源；错在喂入侧 router pad 32768，非实例化错配 |
| `common_L4_1_models_neuro_cross_modal_flow`(XFM) | undiagnosable `mat1(8x256 vs 384x512)` | undiagnosable `mat1(8x256 vs 384x512)` | `init_default` | 同上（router get_latent_dim 对齐 256） |
| `knowledge_transfer_engine` | undiagnosable `mat1(8x64 vs 512x1024)` | undiagnosable `mat1(8x64 vs 512x1024)` | `init_default` | 同上（router 对齐 subspace 512） |
| `lif_neuron_array` | undiagnosable `a(8) vs b(100)` | undiagnosable `a(8) vs b(100)` | `init_default` | 叶神经元原语，需 (B,100,T) 3D 脉冲域 |
| `adaptive_lif_neuron` | undiagnosable `a(8) vs b(64)` | undiagnosable `a(8) vs b(64)` | `init_default` | 叶神经元原语，3D 脉冲域 |
| `hybrid_vla_system_npu_vla` | undiagnosable `mat1(8x64 vs 512x256)` | undiagnosable `mat1(8x64 vs 512x256)` | `init_default` | pending_owner，router 对齐 512 |
| `mind_map_enhanced_fusion` | **ok** `8x64` | **ok** `8x64` | `init_default` | P694 组件侧空图兼容层已生效，本轮保持 |

**诚实结论**：7 组件**无一有 brain_regions yaml / default_params**（探针实证 7/7 落 ③ init_default），故本轮实例化增强对它们是**no-op**——其 shape 错在增强前后一致，已由 `param_source=init_default` 列**如实证明"不是实例化错配，而是喂入侧 router 假象"**。这正是任务预设的第二种结局分支"如实标仍不可诊断+原因"，而非虚标"已消除"。mind_map 维持 P694 已修的 ok 状态。

---

## 四、30/31 可诊断基线回归表（零退化）

| 指标 | 增强前 | 增强后 | Δ |
|------|--------|--------|---|
| 可诊断（ok） | 31 | 32 | **+1** |
| 不可诊断 | 85 | 84 | -1 |
| 总计 | 116 | 116 | 0 |
| **退化（前 ok→后非 ok）** | — | — | **0** |
| **改善（前非 ok→后 ok）** | — | — | **1** |

**唯一改善 = `jepa_world_model`**：
- 增强前 undiagnosable `mat1(8x64 vs 512x256)`（诊断用 `cls()` 默认 visual_dim=512）；
- 增强后 **ok** `adaptive_2d ent=1.9076 shape=8x128 param_source=brain_regions_yaml`（对齐引擎 yaml `visual_dim=128`，电池 [B,128] 命中）。
- 这是本轮增强的**真实收益**：消除了"诊断电池实例化形状与引擎不一致"导致的假 shape 错。

**零退化核验**：增强前 31 个 ok 组件（action_executor/motor_cortex/attention_network/amygdala_emotion_module/vision_understander/four_head_language_model 等含 brain_regions_yaml 实例化的组件）增强后**全部仍 ok**；inspect 过滤/回退安全机制保证参数注入不破坏原 ok 组件。

> 注：增强前后若干 ok 组件的 entropy/curvature 数值有变化（如 pulse_encoder/snn_decoder/touch_spike_train），系 jepa 转为 ok 后多消费了随机数 + 参数化实例化组件权重初始化消费 RNG 所致（固定种子下 RNG 流前移），属代码改变的预期副作用，非状态退化（status 均保持 ok）。同代码双跑逐值一致见 §六。

---

## 五、参数源审计分布（CSV `param_source` 列全量）

| param_source | 数量 | 组件 |
|--------------|------|------|
| `init_default`（③ 无参 cls=__init__ 默认） | 104 | 含 7 目标组件 + 多数叶单元/非 nn.Module |
| `brain_regions_yaml`（① 引擎路径） | 7 | basal_ganglia、jepa_world_model、motor_cortex、recursive_consciousness_core、attention_network、vision_localizer、vision_understander |
| `registry_default_params`（②） | 2 | amygdala_emotion_module、liquid_synapse(构造器仍缺 in_f/out_f 致实例化失败，已如实留痕) |
| `registry_default_params(filtered 4/6)` | 1 | hippocampus_module（6 个 default_params 中 4 个被 __init__ 签名接受，2 个剔除） |
| 空（专用捕获路径，不经 diagnose_one） | 2 | four_head_language_model(hook:output_norm)、vision_encoder_l425(encode_flat) |

---

## 六、验证门禁数字

| 门禁 | 结果 |
|------|------|
| 同种子幂等（20261012 双跑） | final_run1 vs final_run2 逐行 diff = **0 / 117 行** |
| pytest（test_verify_basic_loss_fix + test_smoke） | **656 passed**（62.72s），匹配基线 |
| 架构审查 `scripts/architecture_audit.py` | CRITICAL 0 / ERROR 2（既有：adb_sensor_bridge、xpu_worker_client 未注册）/ WARNING 3（既有：training_engine/training_step_mixin/dashboard 超长，均未触碰）——**0 新增 WARNING** |
| pre-commit（`--files scripts/geometry_diagnose.py`） | Duplicate Class/Import/Change Impact/Layer Taxonomy/Trainable Contract/Config Sync **全 Passed**；Config Linkage Skipped（无配置文件） |
| py_compile | 0 错误 |

---

## 七、诚实边界（规则 Q）

1. **未虚标 7 组件"已消除"**：7 目标组件无参数源，实例化增强对其 no-op；其 shape 错在增强前后一致，已由 `param_source=init_default` 证明是**喂入侧 router 假象**而非实例化错配。要真正喂通需动 try_capture 电池或 component_io_router，本轮按任务约束**禁碰**，故如实标"仍不可诊断+原因"。
2. **jepa 改善是真收益**：唯一由"诊断电池实例化与引擎不一致"导致的假错被消除（512→128 对齐），非虚增。
3. **参数注入有安全兜底**：inspect 签名过滤 + TypeError 回退，保证不因参数不匹配（如 four_head 嵌套 dict）破坏组件或基线。
4. **本轮零碰 router / brain_regions yaml 写 / try_capture 电池**；他线在途文件（train_infer_loop.yaml、graph_snapshot.json、P690、统一索引 M 等）零触碰。
