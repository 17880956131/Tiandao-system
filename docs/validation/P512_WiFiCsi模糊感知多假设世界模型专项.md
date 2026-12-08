# P512 WiFi CSI 模糊感知 → 多假设世界模型 专项

> **编号分配**：查 `_P系列专项文档统一索引.md` 第五章登记表，最新 P511（2026-10-06），取 **P512**（P431 闸门）。
> **状态**：✅ 一期组件落地 + 验证；✅ 二期多假设消费闭环落地 + 验证（2026-10-06）。
> **关联**：P225（触觉感知接入范式）、P366/P368（TrainableComponent 统一接口）、P304（世界模型统一方案）、P499（具身桌面）、P511（进化驱动层）。
> **核心结论（先读）**：WiFi 是**粗粒度模糊感知源**（距离分辨率受带宽锁死，无法做穿透结构反演），因此落地目标定为**"模糊感知 → 诚实的多假设置信度推断"**，**禁止**把模型输出解释为"清晰成像"。

---

## 一、背景与目标

讨论结论：微波穿透反射建模的探测设备分两类——

| 设备类型 | 距离分辨率 ΔR=c/(2B) | 定位 | 能做什么 |
|---|---|---|---|
| WiFi（802.11，双向通信协议） | 20MHz→7.5m；80MHz→1.9m；160MHz→0.94m | **模糊感知源** | 存在/活动/粗位置语义推断 |
| UWB / 毫米波雷达（主动探测） | 1GHz→15cm；4GHz→3.8cm | 结构反演设备 | 穿透成像、内部结构反演 |

本专项采用 **WiFi 作为模糊感知源**：接受其模糊性，用世界模型 / 全脑模型的生成先验补全欠定信息，输出**多假设 + 置信度**，而非追求伪清晰的成像。

**一期目标（本专项落地）**：
1. 新增 `wifi_csi` 感知模态适配器（`SensorAdapter` 扩展点）。
2. 新增 `WiFiCsiComponent`（`BaseTrainableComponent`），实现 **VAE 式多假设输出**（latent_mean / latent_logvar → 采样 N 个假设 latent），自监督重建训练。
3. 配置化注册（`trainable_components.yaml` + 脑区配置 + `quick_reference`）。
4. 单元验证（接口 + 梯度 + 多假设分布 + 重建）。

**二期待办（不在本期）**：`world_model` 消费多假设 latent 做开放问题驱动，`causal_reasoning_network` 消费假设集生成待验证假设，详见 §八。

---

## 二、信息边界（诚实声明，不可省略）

1. **模糊→清晰是幻觉补全，不是测量**：WiFi 分辨率 0.94m，cm 级结构在回波中不存在。模型"推演清晰化"输出的是**有根据的编造**，不是测得的事实。
2. **禁止无验证闭环的"自我清晰化"**：无真值/反馈时反复自举推演会累积幻觉（"推演天机走火入魔"）。本期组件输出**显式不确定性**（logvar / 假设分布），让下游始终知道"自己不知道"。
3. **先验来源依赖数据**：世界模型要"会猜"，需用真实/仿真 CSI 数据教会"回波↔场景"对应关系；真实 CSI 稀缺，仿真数据存在 sim-to-real gap（需实测介电参数校准）。

---

## 三、复用点盘点（先查不造轮子）

| 复用点 | 位置 | 用途 |
|---|---|---|
| `SensorAdapter` 基类 | `src/common/L3_0_base/base/sensory/sensor_adapter.py` | wifi_csi 适配器继承 |
| `OmniModalEncoder` 电磁模态 `em_field` | `src/common/L3_0_base/omni/modal/encoder.py` | 已支持 `encode_em_field(rf_data)`，作为 CSI→tokens 消费通道 |
| `BaseTrainableComponent` | `src/common/L3_0_base/base/trainer/trainable_component.py` | 训练接口基类 |
| `TrainStepResult` / `ComponentTrainConfig` | `src/common/L1_0_definitions/trainer_types.py` | 训练协议 |
| `TouchEncoder` 范式 | `src/common/L4_1_models/perception/touch/encoder.py` | 感知组件自监督重建范式（P366/P225） |
| world_model 脑区配置 | `configs/model/brain_regions/world_model.yaml` | 二期接线目标 |

---

## 四、落地范围（一期）

- **感知层**：`WiFiCsiSensorAdapter(SensorAdapter)`，`modality_name="wifi_csi"`，`read()` 返回仿真 CSI 特征（幅度/相位/多径，默认 64 维）。
- **模型层**：`WiFiCsiComponent(BaseTrainableComponent)`，位于 `src/common/L4_1_models/sensory/wifi_csi.py`。
- **配置层**：注册 `trainable_components.yaml`（sensory 脑区）+ 更新 `quick_reference.yaml`。
- **验证层**：`tests/test_wifi_csi.py`。

**不触碰**：不改 `WorldModelBase`、不改 `OmniModalEncoder` 既有逻辑（`em_field` 已足够，避免架构审查风险）。

---

## 五、组件设计（WiFiCsiComponent）

```
CSI 特征 x (batch, input_dim=64)
  → encoder: Linear→ReLU→LayerNorm→Linear→LatentHead
      ├─  μ   (batch, latent_dim)     # 均值（最可信假设）
      └─ logvar (batch, latent_dim)   # 对数方差（显式不确定性）
  → decoder: latent→重建 x̂            # 自监督重建（学习可测部分）
  → 输出：多假设 latent = μ + ε·exp(0.5·logvar)，ε~N(0,1)，可采样 N 次
```

- **train_step**：重建 MSE + KL 正则（VAE 目标）→ `TrainStepResult(loss, metrics)`。
- **predict_hypotheses(n)**：采样 n 个假设 latent + 每假设置信度（基于方差），供因果推理/世界模型消费。
- **接口**：`get_component_name()` / `train_step()` 必须实现；继承 `BaseTrainableComponent` 自动获得 `save_state/load_state/restore` 统一状态协议。
- **批键名**：`wifi_csi` / `csi` / `rf`（对齐 P0-2 标准键名规则，缺失即降级报错）。

---

## 六、配置注册

```yaml
# configs/services/training/trainable/trainable_components.yaml（新增段）
- id: wifi_csi
  component_type: algorithm
  brain_region: sensory
  file: src/common/L4_1_models/sensory/wifi_csi.py
  class: WiFiCsiComponent
  config_section: wifi_csi_train
  enabled: true

# 超参数段（禁止硬编码）
wifi_csi_train:
  input_dim: 64
  latent_dim: 128
  hidden_dim: 256
  loss_weight: 0.5
  learning_rate: 0.0001
```

---

## 七、验证方案

| 验证项 | 方法 | 通过标准 |
|---|---|---|
| 接口 | 单测 | `get_component_name()`/`train_step` 返回 `TrainStepResult`，loss 含 `grad_fn` |
| 梯度 | 单测 | `loss.backward()` 后全部参数梯度非空 |
| 多假设 | 单测 | `predict_hypotheses(8)` 输出 8 个假设，方差>0，均值接近 μ |
| 重建 | 单测 | 训练 20 步后重建 MSE 下降 |
| 架构 | `python scripts/architecture_audit.py` | 无新增 WARNING |

---

## 八、二期落地记录（world_model 多假设消费，✅ 已完成 2026-10-06）

**新增组件**：`MultiHypothesisWorldModel`
- 位置：`src/common/L4_1_models/world_model/multi_hypothesis.py`
- 继承 `BaseTrainableComponent`（P373 推荐基类），不改权威 `BaseWorldModel` / 废弃 `WorldModelBase`
- **随机预测（MC 采样）** 替代单点预测：`predict_scenarios(n)` 输出 n 个未来场景假设 latent + 置信度（方差大→置信度低）
- **消费 wifi_csi 假设 latent**：`WiFiCsiComponent.predict_hypotheses → mu` 作为条件输入，与当前世界状态融合
- **开放问题驱动**：`rank_hypotheses()` 按置信度排序，低置信度假设标记为 `verify`（待验证开放问题）+ 验证动作建议（加传感器/移动探测/询问），杜绝无反馈"自我清晰化"幻觉堆积

**配置注册**（均配置化，禁止硬编码）：
- `trainable_components.yaml`：`multi_hypothesis_world_model`（world_model 脑区）
- `unified_training.yaml`：`multi_hypothesis_world_model_train` 超参段
- `quick_reference.yaml`：world_model/training 黄页登记

**验证**（`tests/test_multi_hypothesis_world_model.py`，8 用例全通过）：
- 接口 / 梯度回流 / 多假设场景预测 / rank_hypotheses 待验证标记 / 配置完整性
- **闭环集成**：WiFiCsiComponent → MultiHypothesisWorldModel 端到端假设预测 + 训练梯度通过

**遗留（诚实声明，后续阶段）**：
- ~~`causal_reasoning_network` 深度接线为后续~~ → **✅ 已落地**：新增 `HypothesisReasoner`（推理脑区），复用 `CausalReasoningNetwork.forward` 对每个假设做因果评估，按"因果结论分歧度 + 置信度"输出 per-hypothesis 验证优先级 + 验证动作（加传感器/移动探测/询问），把待验证假设接入因果推理闭环，杜绝无反馈自我推演。
- ~~训练数据仍为仿真 CSI~~ → **✅ 数据源接入就绪（P512④）**：`WiFiCsiSensorAdapter` 升级为多数据源可插拔（`sim` 仿真默认 / `file` 真实 CSI 文件 npy+csv / `live` 实时网卡流预留），`file` 数据源解析（含 3D 子载波×幅度/相位/多径展平）+ 线性归一化 + 对齐 64 维已实现并单测验证（3 用例，含缺失降级）。**仍未做**：真实数据集校准（介电/信道参数）待有真实采集数据后接入；`live` 实时采集需 Linux + Intel5300/Atheros/Nexmon 驱动，Windows 环境不可用（接口预留，降级仿真并告警）。Intel 5300 `.dat` 原始格式解析属采集侧专用解析器，本项目对接已预处理特征文件（npy/csv）。

**三段完整闭环（WiFiCsi → MultiHypothesisWorldModel → HypothesisReasoner）已端到端跑通并单测验证**：
1. `WiFiCsiComponent.predict_hypotheses` → 模糊 CSI 编码为多假设 latent
2. `MultiHypothesisWorldModel.rank_hypotheses` → 未来假设集 + 置信度 + 待验证标签
3. `HypothesisReasoner.prioritize_hypotheses` → 因果验证优先级 + 验证动作（开放问题驱动）

**感知不确定性端到端传导（③，✅ 已实现 2026-10-06）**：`WiFiCsiComponent` 现把 `mu` + `logvar` 一并传入 `MultiHypothesisWorldModel`，世界模型可感知输入模糊程度——wifi `logvar` 越大，未来不确定性越大、置信度越低、更多假设被标记待验证（"更模糊→更多待验证"成立，确定性单测 `test_multi_hypothesis_sensory_uncertainty_transfer` 验证）。注入强度由超参 `sensory_unc_weight` 控制（配置化，默认 0.5）；`predict_scenarios`/`rank_hypotheses`/`forward`/`train_step` 均支持可选 `csi_logvar`（batch 键 `csi_logvar`/`wifi_csi_logvar`），缺省不注入，向后兼容。

**架构审查收尾（②，✅ 已清零 2026-10-06）**：
- 修复 9 个引擎模块 REG-001 误报：审查工具只认 `python_path:`/`path:`/`file:` 字段，而 `engine_router.yaml` 用 `class:` 登记引擎 → 新建 `configs/model/module_registry/engines_registry.yaml` 用 `python_path:` 补齐台账（引擎配置真源仍是 engine_router.yaml，不改变运行时行为）
- 修复 `full_brain_engine.py` 导入缺陷：`common.L4_0_engines.engine.model_engine_base`（不存在的子包）→ 真实路径 `common.L4_0_engines.model_engine_base`
- 清理 2 个存量 WARNING：① `dashboard.py` 行长 1056→1000（压缩冗余空行/装饰分隔横幅，纯格式，逻辑未动）；② `assembler/registry.py` PRELOAD-STRUCT（审计脚本改指向真实现 `common/L4_0_engines/system/component_registry.py`，外部声明闭环完好）
- **最终架构审查：CRITICAL 0 / ERROR 0 / WARNING 0（彻底清零）**

**真实数据对接 + 通用化配置（⑤，✅ 已落地 2026-10-06）**：
- **检查系统 WiFi**：Intel Wi-Fi 6 AX203 已连接 `Flymodem6840`（2.4GHz / 信道1 / 802.11ax，RSSI **-18dBm**，信号 **99%**，收发 229Mbps），周边 12 个网络可扫描（含 5GHz/802.11be 邻居）
- **新增 `system` 数据源**：`WiFiCsiSensorAdapter(source="system")` 实时解析 netsh——当前连接（RSSI/信号/信道/频段/速率）+ 周边 BSSID 信号指纹（按信号降序 top19）→ 归一化 64 维真实特征；`scan_interval_s` 内缓存（netsh 子进程开销大）；查询失败诚实降级仿真
- **通用化配置**：新建 `configs/systems/sensory_wifi_csi.yaml`（系统级，P372 分层），`source/source_path/feature_dim/sample_rate/scan_interval_s/bandwidth_mhz` 全部配置驱动；适配器构造未显式传参时经 config_router（自动扫描注册名 `systems_sensory_wifi_csi`）读取默认
- **诚实边界**：当前 Windows 环境能拿到的是**链路/信号级 WiFi 数据**（RSSI/信号/信道/速率/邻居指纹），非物理层 CSI——AX203 的 Windows 驱动不暴露 CSI；物理层 CSI 仍需 Linux + 专用网卡（live 数据源预留）
- **验证**：4 个新单测（netsh 解析纯函数 / 配置默认值 / 真实环境 smoke / 适配器兼容），**30 个单测全过**
- **端到端演练**（`tmp/e2e_wifi_system_demo.py`，验证脚本）：真实 WiFi 信号（RSSI -17~-18dBm/信号99%）→ `WiFiCsiComponent.predict_hypotheses` 多假设编码 → `MultiHypothesisWorldModel` 未来假设推演（真实输入置信度 0.351 < 仿真 0.364，感知不确定性传导生效）→ `HypothesisReasoner` 因果验证优先级 → 8/8 假设标记待验证并给出验证动作。**闭环贯通**；诚实声明：组件随机初始化，数值仅演示机制与传导方向，不代表真实可信度。

**物理层 CSI 采集方案（live 数据源点亮路径，设计 · 未实施）**：

| 方案 | 硬件 | 软件 | 子载波 | 特点 | 成本/门槛 |
|---|---|---|---|---|---|
| Intel 5300 CSI Tool | Intel 5300 网卡（802.11n 老卡） | linux-80211n-csitool | 30 | 学术标准，`.dat` 有公开解析器，文献最多 | 网卡二手约 50-100 元；需 Linux + 老内核兼容（内核≥2.6.30 限制） |
| Atheros CSI | AR9580/AR9380 | Atheros-CSI-Tool | 56/114 | 分辨率更高 | 特定芯片难买，编译门槛高 |
| Nexmon CSI | Broadcom（树莓派 3B+/4 板载） | nexmon_csi | 80MHz→256 | 现代生态，分辨率可达 0.94m 级 | 树莓派约 200-300 元 + SD 卡 |
| ESP32-CSI | ESP32 模组（IoT） | esp32-csi-tool | 2.4GHz 多子载波 | **最便宜**，独立采集设备，与采集机 USB 串口对接 | 模组 20-50 元；CSI 质量低于 5300 |

**推荐路径（诚实评估）**：
1. **最快验证闭环**：ESP32-CSI（约 20-50 元）——独立 AP 角色采集 2.4GHz CSI，经 USB 串口发给本机，本机 `live` 数据源解析；成本最低、最易买到，先验证"物理层 CSI → 世界模型"端到端是否带来信号级数据没有的增益
2. **学术标准对照**：Intel 5300 CSI Tool——30 子载波，`.dat` 采集侧解析后导出 npy（3D 子载波×幅度/相位）→ 走 `file` 数据源（P512④ 已支持），无需本机 Linux
3. **高分辨率**：Nexmon 树莓派——80MHz/256 子载波，距离分辨率接近 0.94m，适合后续做房间级感知实验

**接入链路**：采集设备（ESP32/树莓派/5300 采集机）→ 预处理（幅度/相位/多径展平 + 归一化 64 维）→ `file`（npy 落盘）或 `live`（串口/网络流实时）→ `WiFiCsiSensorAdapter` → 世界模型。**不改任何建模代码**，只切 `source` 配置。

**诚实限制**：
- 物理层 CSI 仍需**一台独立采集设备**（不在本项目 Windows 机）；当前 Windows 环境无物理层 CSI 采集能力
- 穿透建模仍受带宽物理极限约束（80MHz→1.9m），CSI 提升的是"同位置多子载波特征"而非空间分辨率
- 采集设备与场景的真实介电参数校准（sim-to-real）需实测数据后才能做

**真实 CSI 数据集接入（⑥，✅ 已落地 2026-10-06）**：
- **数据获取**：Widar3.0（清华 MobiSense 官方，Intel 5300 采集，30 子载波 × 3 天线）经**清华云盘**（cloud.tsinghua.edu.cn，国内可达；zenodo.org 在本机被 DNS 污染解析到 0.0.0.0，已验证换道）下载 `20181128.zip`（1GB，4502 个 `.dat`）
- **格式解析**：Widar3.0 `.dat` 为 TLV 包装的 bfee 记录（3 字节头：field_len BE u16 + code，code=187 为 beamforming feedback）——已按官方 `read_bf_file.m`/`read_bfee.c` 逻辑用 Python 重写解析器（`tmp/parse_bfee.py`），样例 `log.all_csi.6.7.6` 验证 29 条记录，Nrx=3/Ntx=1 → 每记录 90 复数
- **特征化**（`tmp/preprocess_widar.py`）：90 复数（30 子载波×3 天线）→ 幅度+相位各 32 维（均匀降采样，归一化 [0,1]）→ **64 维特征 npy**（`data/csi_datasets/widar3_sample/widar3_csi_features.npy`，1000 条，含真实测量噪声 noise=-127dB）
- **通用化配置切换**：`configs/systems/sensory_wifi_csi.yaml` 默认 `source: file` + `source_path` 指向真实 npy；`_load_file_samples` 补走 `path_canon.canonicalize()`（P382 数据路径规范）
- **验证**：新增真实数据单测（64 维/归一化/逐样本轮询不同），**31 个单测全过**；端到端演练（`tmp/e2e_wifi_real_csi.py`）：真实 CSI → 多假设编码（置信度 0.478 < 仿真 0.501）→ 世界模型推演（未来置信度 0.358 < 仿真 0.364，真实数据更"模糊更谨慎"）→ 因果推理 8/8 待验证，**真实物理层 CSI 已进入全脑感知链路**
- **诚实边界**：1000 条来自单日单用户手势数据（user6），未做训练/校准；组件随机初始化，数值仅演示链路贯通；特征为幅度+相位降采样，未滤波去噪——世界模型面对的是真实噪声

---

## 九、风险与诚实声明

- **sim-to-real gap**：仿真 CSI 训练的感知迁移到真实 WiFi 环境可能失效，介电/信道参数需实测校准。
- **幻觉风险**：多假设输出的可信度需校准（对齐置信度与真实命中率），否则高置信度假设也可能是错的。
- **本期范围限制**：一期只交付组件 + 验证；"wifi_csi → world_model → 闭环"全链为二期，未完成前不得宣称端到端可用。

---

## 十、装配链审计（✅ 2026-10-06，18/18 断言通过）

**背景**：审计"波段感知在装配链里是否真实启动"（P488 铁律：配置 enabled 存在 ≠ 真实装配）。

**方法**：`tmp/verify_p512_assembly.py`（可复跑）——用引擎同款配置加载路径对三组件做 18 项断言：配置登记 → import → 实例化（配置驱动超参）→ `__call__`（call_specs 匹配，防 P466 类静默失败）→ get_component_name → train_step 梯度回流（loss 含 grad_fn）→ **引擎级** `WholeBrainTrainingEngine.load_trainable_components_from_config("unified_training")` 真实加载。

**结果（18/18 全过）**：

| 层 | 结论 |
|---|---|
| 配置登记（trainable_components.yaml） | 3/3 在列 |
| 组件 import / 实例化 / `__call__` / 协议 | 3/3 通过（构造全有默认值，init_args={} 可装配） |
| train_step 梯度回流 | 3/3 通过（wifi_csi/multi_hypothesis 直收感知键；hypothesis_reasoner 按依赖链消费上游 rank 输出） |
| **引擎真实加载** | `load_trainable_components_from_config` 加载 **59 个组件**，wifi_csi / multi_hypothesis_world_model / hypothesis_reasoner **均在列** |
| 系统级配置（sensory_wifi_csi.yaml） | 字段齐全（source/source_path/feature_dim/sample_rate/scan_interval_s/bandwidth_mhz）/ 维度对齐（64）/ file 数据存在 |

**配置链完整闭环（6 层）**：trainable_components.yaml（登记）→ unified_training.yaml（`_includes` 聚合）→ call_specs.yaml（`__call__` 匹配 + requires 依赖链）→ wiring_rules.yaml（bootstrap 3 条接线）→ module_registry 分片（已登记）→ sensory_wifi_csi.yaml（系统级配置）。

**已知边界（诚实声明，非断点）**：
- 验证范围 = **可装配 + 引擎真实加载**（P488 要求的装配证据），非"完整系统已运行并持续调度"（后者需启动系统约 2-3 分钟装配）；
- 三组件仍**随机初始化未训练**，数值仅演示链路；
- 引擎加载时 4 个**存量组件**被跳过（spatial_perception_bridge / spatial_reasoning_bridge / joint_physical_inference / reasoning_trace_collector 无 train_step，与 P512 无关）；
- 修复记录（审计过程自身）：验证脚本两处修正——`file:` 字段 src/ 前缀转模块路径；引擎需先 `load_trainable_components_from_config` 再取组件（P363 新路径，training_engine L925 注释确认），均非项目缺陷。

**结论**：波段（WiFi CSI）感知在装配链**真实启动**。下一步短板不是装配，而是用真实数据训练组件（置信度校准）。

---

## 十一、运行时数据链修复（✅ 2026-10-06，四问诊断闭环）

**背景**：用户四问验收——训练推理循环是否自动开始 / 训练数据是否自动扫描 / 视觉 HUD 是否自显示 / 波段是否自动推理学习。诊断结论：①②机制已自动启用；③HUD 前端不存在（P461 已清除 hud_monitor）；④波段**装配在但数据供给断链**——batch 无 `wifi_csi/csi/rf` 键 → `wifi_csi.train_step` 每步 raise 被吞 → 从未真正学习。

**修复（4 处改动，全部配置/代码直改，无新模块）**：

| 位置 | 改动 |
|---|---|
| `joint_batch_assembler_mixin.py` | `assemble_joint_batch` 加 `wifi_csi` 键（WiFiCsiSensorAdapter 文件源→Widar3 真实 CSI，仿真降级兜底）+ `_wifi_source` 标注 |
| `whole_brain_data_buffer.py` | 合成批加 `wifi_csi`(64) + `wifi_csi_latent`(128) 兜底键 |
| `training_step_mixin.py` | 真实覆盖 `_key_map` 加 `wifi_csi`；统一循环加依赖链填充段（wifi_csi encode → `wifi_csi_latent` + `csi_logvar`，detach 防共享计算图 P0-2） |
| `serve_train_coordinator.py` | 推理相位（P489）ready 加 `wifi_csi`/`multi_hypothesis_world_model`；感知数据段提取 `wifi_csi` 特征；波段推理段：CSI→多假设编码→`mhw.forward(latent, state, logvar)` |

**关键修复细节**：`WiFiCsiComponent.forward` 返回 **tuple (recon, mu, logvar, z)** 而非 dict——首版填充/推理代码判断 `isinstance(_enc, dict)` 全部短路失效，统一改为兼容 tuple/dict 解析后生效。

**验证（`tmp/verify_p512_data_chain.py` 可复跑）**：
- ✅ `WiFiCsiSensorAdapter.read()` 返回 64 维真实 CSI（source=file，Widar3）
- ✅ `assemble_joint_batch` 输出 `wifi_csi` (2,64) **source=real_file**
- ✅ `wifi_csi.train_step` loss 含梯度（20 参数），**10 步收敛 0.118 → 0.007**（真实数据驱动）
- ✅ 统一训练路径 `train_component_step`：wifi_csi loss=0.115、multi_hypothesis_world_model loss=0.313（128 维 latent+logvar 注入生效）
- ✅ pytest 31/31 通过；架构审查 0 ERROR / 0 WARNING

**已知边界（诚实声明）**：
- `hypothesis_reasoner` 统一训练仍缺 `hypotheses` 键（需上游 multi_hypothesis rank 输出构造，属三期依赖链，本次未接）；
- `_system_mount.yaml` 感知装配未挂 WiFi 传感器（`UnifiedSensorPool.auto_configure` 无 wifi 类型，硬挂有破坏装配风险；数据链已在 batch/推理相位直接实例化适配器打通）；
- 波段置信度校准（对齐假设命中率）仍需三期真实数据训练。

### 11.2 第一人称视觉 HUD 自显示（✅ 2026-10-06）

**背景**：四问验收③——"视觉接入后第一人称 HUD 不自显示"。诊断：后端视觉感知已接入（P277/P278），但**前端无 HUD 面板**（P461 已清除历史 hud_monitor 页面），console 路由无摄像头画面 API。

**修复（3 处，配置驱动 + 热更新）**：

| 位置 | 改动 |
|---|---|
| `console_routes.py` | 新增 `GET /api/console/vision`：取硬件池 `UnifiedSensorPool` 最新 `camera/rgb` 帧 → JPEG base64（质量 70）；无摄像头/无帧 → **诚实降级** `available=false + reason`，不阻塞控制台 |
| `console.html` | RENDER 新增 `vision_hud`：第一人称画面 `<img>`（base64）+ 源/时间/尺寸状态栏；无画面显示原因占位 |
| `console_components.yaml` | 新增 `vision_hud` 面板（api=/api/console/vision，poll 2s，仅控制端）——**前端自动轮询自显示** |

**验证**：
- ✅ 无摄像头路径：`available=false, reason="无摄像头帧（硬件池未 push camera/rgb；接入摄像头后自显示）"`
- ✅ 有帧路径（注入模拟 120×160×3 帧）：`available=true`，JPEG magic `b'\xff\xd8'` 正确，base64 编码成功
- ✅ 架构审查 0 ERROR / 0 WARNING

**边界（诚实声明）**：本机无物理摄像头，有帧路径用注入帧验证（编码逻辑正确）；真实摄像头接入后 `SensorPool` 自动 push `camera/rgb`，HUD 即自显示。HUD 归属 P499 具身桌面方向（第一人称视角），本次为最小可用版本。

### 11.3 摄像头黑帧根因定位与黑帧保护（✅ 2026-10-06）

**问题**：HUD 无画面、P277 真实优先视觉训练吃到黑帧。逐项实测定位：

| 检查项 | 结果 |
|---|---|
| 硬件（相机 App MF 路径） | ✅ 正常画面（XiaoMi WebCam，USB，PnP OK） |
| OS 权限 | ✅ UWP+桌面应用均 Allow（HKCU/HKLM ConsentStore） |
| 占用/光照/镜头盖 | ✅ 均排除（补光实验无改善，用户确认镜头盖正常） |
| cv2 DSHOW / MSMF | ❌ 黑帧（均值~5/255，std~3，持续） |
| ffmpeg DShow / pyav | ❌ 黑帧 / I/O error（强制格式直接 I/O error） |
| 驱动栈 | **微软 usbvideo.sys（UVC 标准驱动），无厂商驱动**（免驱摄像头） |

**根因**：XiaoMi WebCam 是**免驱 UVC 摄像头**（usbvideo.sys 微软标准驱动），固件声明格式经 **DirectShow 老框架（ksproxy 代理）协商输出黑帧**；Media Foundation 框架（相机 App）UVC 原生支持正常。即"**老框架 × 新款 UVC 设备**"的兼容缺口，非厂商驱动缺陷（无厂商驱动可装，重装无效）。

**Python MF 路径不可行（如实记录）**：winsdk 1.0.0b10 `create_frame_reader_async`/`prepare_low_lag_photo_capture_async` 均 API 参数 bug；pywinrt 无适配版本。当前 Python 生态无可用 MF 绑定。

**黑帧保护（已落地）**：
- `UnifiedHardwarePool._capture_real`：黑帧检测（`std < camera.black_frame_std` 默认 6.0 → 跳过推送 + 计数 + 前 3 次诚实告警），**防止黑帧污染视觉训练与 HUD**。实测：XiaoMi WebCam 20 帧全拦（std 2.3~3.7），SensorPool camera/rgb 干净无黑帧。
- HUD 降级文案修正：诚实区分"采集线程未启动 / 摄像头 DShow 黑帧已被拦截"，不再误导为"无摄像头"。
- 架构审查 0 ERROR / 0 WARNING。

**后续路径（待用户选择）**：① 接入 DShow 兼容摄像头（UGREEN Camera 插上后 PnP 若转 OK 即验证）；② 换采集路径（MF 库成熟后再接）。

### 11.4 前端"模型第一视角"画面修复（✅ 2026-10-07）

**问题**：训练仪表盘"音视频-模型第一视角"区完全空白（用户截图证据）。四问验收④关联——"前端看不到画面"。

**三因定位（逐项实测）**：

| 层 | 之前的问题 | 结论 |
|---|---|---|
| 虚拟屏画布 | 该区轮询 `/api/screen/snapshot`，返回"虚拟屏认知画布"（模型作画输出）——`fill_ratio=0` 常态空，dashboard.py 注释明确"不是真实视觉输入" | 前端拿到的就是空白画布 |
| 摄像头帧 | XiaoMi WebCam DShow 纯黑帧（mean~1.0 std=0.0）→ 被黑帧保护（11.3）拦截，SensorPool camera/rgb 无帧 | 回退真实帧无源可用 |
| 服务桌面 | 后台服务进程无桌面句柄：mss 缺库（python-sdk 环境 MISSING）、ImageGrab 在请求线程失败、subprocess PIL 截屏受后台会话限制不可靠 | 屏幕截屏路全部不可行 |

**修复迭代（4 版）**：摄像头帧回退（黑帧拦截，不成立）→ mss 截屏（缺库）→ subprocess PIL 截屏（后台无桌面句柄）→ **最终：`/api/screen/snapshot` 无条件返回合成感知状态画面**（PIL 纯内存绘制 Image.new/ImageDraw + 微软雅黑 msyh.ttc 字体——零桌面/零硬件依赖，必成功）。

**关键实证（铁证链）**：
- **加载探针**：dashboard.py 顶部临时探针（写 tmp/dashboard_loaded_probe.txt）确认所有实例（pid=14920/16664/9952/4188 先后）均加载新版——排除"服务加载旧副本"疑云（此前 source=virtual 之谜的根因：实例启动时刻早于合成版落盘时刻，加载旧版；统一重启后全部加载新版）。
- **接口实测**：`curl /api/screen/snapshot` → HTTP 200、`source=synthetic_state`、JPEG 9401B；Read 读图确认渲染正常（标题/时间/模态/统计/循环状态，中文无乱码）。
- **统计键名对齐**：UnifiedSensorPool 真实统计为 `get_statistics()` → `pushed/consumed/dropped` + `topics/subscribers/preprocessors`（非 frames/audio/touch）；合成画面已改为显示推送/消费/丢弃真实值。

**探针清理（P145）**：探针代码与探针文件已删除，`py_compile` 通过。

**诚实声明**：当前画面为**感知状态合成面板**（source=synthetic_state，非摄像头实景）。回退链（真实帧 → 截屏 → 合成）逻辑保留在代码注释中，待摄像头（DShow 兼容）或桌面条件修复后可自动优先真实帧。摄像头黑帧最终物理根因（物理快门 vs 驱动 filter 缺陷）未定论；系统常驻方式（计划任务 vs watchdog）待用户拍板。

### 11.5 行数治理与系统常驻方式（✅ 2026-10-07）

**① dashboard.py 行数治理（1130 → 970，架构审查 1 WARNING → 0）**：

- 按 P168 模式，将「屏幕快照/感知画面」功能域（screen_snapshot，含此前无条件合成逻辑 + 不可达死代码 163 行）提取至新模块 `src/common/L5_2_services/api/stream/server/dashboard_screen.py`（77 行，子模块 import app + @app.route 注册，dashboard.py import 装载）。
- 顺带清理：旧函数体 272-377 行为不可达死代码（早期无条件 return 后遗留，vs 未定义但从不执行）——提取时整体删除。
- 验证：dashboard.py 970 行（< 1000 达标）、dashboard_screen.py 77 行、双文件 py_compile 通过、架构审查 0 ERROR / 0 WARNING、重启后 /api/screen/snapshot 实测 source=synthetic_state + JPEG 9883B（拆分无回归）。

**② 系统常驻方式拍板（计划任务 TiandaoSystemService）**：

| 方式 | 结论 |
|---|---|
| 手动 Start-Process | ❌ 受 P484 Job Object 连带杀（父 shell 退出即死） |
| watchdog 循环重启 | ⚠️ 仅崩溃自动恢复场景；频繁手动杀进程触发 crash 计数（曾 FATAL crashes=7）→ 套娃互踩 |
| **计划任务 TiandaoSystemService** | ✅ **选定常驻**（State=Ready 只触发不自动循环；独立会话不受 Job Object 连带杀） |

- 落地：`Start-ScheduledTask -TaskName 'TiandaoSystemService'` 拉起实例（实测 State=Running，进程树 8:31-8:32 创建）→ start_service.bat → .venv start.py。
- watchdog 配置保留（cooldown_seconds=60 / crash_threshold=2 / recover_after_minutes=30）——健康崩溃场景自动恢复能力不关闭。
- 操作红线：**验证完毕后不要手动杀进程**（触发 watchdog 恢复循环）；需要重启走计划任务。

### 11.6 方案B：屏幕截屏复活 + 认知识别叠加（✅ 2026-10-07）

**目标**（用户定义）"模型第一视角 = 认知视角（识别/理解/推理结果）+ 原始画面"。

**落地**：

| 层 | 改动 | 实证 |
|---|---|---|
| 原始画面通道 | `/api/screen/snapshot` 优先屏幕截屏（`ImageGrab` → subprocess 兜底）→ 失败合成感知状态面板 | **source=screen**（真实屏幕画面，读图确认：界面/菜单/任务栏可见） |
| 模型认知叠加 | YOLO 识别结果（`_vision_state.objects`）叠加画面顶部"模型视角 …"条 | 叠加条渲染确认（深色条+黄字） |
| YOLO 权重加载 | 根因修复：`_load_yolo_background` 从未被调用 + 服务解释器（python-sdk）缺 ultralytics → 装 ultralytics（torch 已有） | **yolo_ready=true**、worker 实时运行 |
| 视觉输入链 | `_get_camera_frame` 摄像头帧加黑帧检测（std<6 跳过）+ 屏幕截屏兜底 | worker source=camera（实际帧可能来自屏幕） |

**根因链（YOLO"卡死"之谜破案）**：历史注释"ultralytics import 卡死"为误标——venv 实测 import 3.1s + CPU 推理 2s/帧完全可用。真实根因：① `_load_yolo_background` 无调用点（从未尝试加载）；② 生产服务跑在 python-sdk 解释器（缺 ultralytics，非 venv）→ 加载必然失败；③ 装 ultralytics 后即成功。

**诚实声明**：识别内容（objects）当前为空——当前屏幕（AI 聊天界面）无 COCO 可识别物体；识别链已就绪（yolo=true + 真实帧 + 4s 轮询），屏幕出现典型物体（人/电子设备/家具等）时自动识别并叠加显示。注入认知（injected）随识别结果联动（无概念不注入，不假装有结果）。

### 11.7 统一视觉感知流水线（✅ 2026-10-07）

**用户架构观**："图像识别和视频识别、图像理解、视频理解是一条处理流水线"——视频只是帧序列的时序形态，不应碎片化。据此把视觉感知统一为一条流水线，图像/视频同管线：

```
输入帧(图像/视频帧) → ①检测识别(YOLO权重) → ②特征编码(帧能量/置信度向量)
→ ③语义理解(规则映射层) → ④时序聚合(视频形态:出现/消失/持续)
→ ⑤图谱联动(知识图谱三元组) → ⑥认知注入(consciousness) → ⑦第一视角呈现(识别+理解叠加)
```

**落地**：

| 阶段 | 实现 | 位置 |
|---|---|---|
| ③语义理解 | COCO 类目→中文映射 + 场景规则（共现≥2 才认定场景，单物体不误判） | 新建 `dashboard_vision.py`（109→157 行） |
| ④时序聚合 | 跨帧识别差 → 出现/消失/初始识别事件（视频识别=帧序列时序观察） | 同上 |
| ⑤图谱联动 | `_kg_lookup` 从 dashboard.py 迁入（流水线阶段归位，dashboard.py 1010→991 行达标） | 同上 |
| ①⑦ | worker 升级调用语义/时序层；叠加条显示"识别:… \| 理解:…" | `dashboard.py`（_vision_worker）+ `dashboard_screen.py` |

**验证**：
- API 实证：`/api/vision/perception` 返回 `understand="未识别到典型物体（视觉输入持续监测中）"`、`events=[]`（无物体→诚实监测态，字段生效）
- 单元验证 ALL_PASS（tmp/verify_vision_pipeline.py）：交通/办公/室内场景规则命中、单物体默认描述（中文映射）、出现/消失/初始识别事件、图谱联动读真实 knowledge_graph.json、描述文本
- 架构审查：**0 ERROR / 0 WARNING / 0 CRITICAL**（dashboard.py 991 行、dashboard_vision.py 157 行）

**诚实声明**：③语义理解当前为**规则映射层**（COCO 类目→中文场景描述），非深度学习语义模型——最小可用视觉理解；后续可接入多模态语言模型增强。④时序聚合为帧间差事件（轻量视频理解）——完整视频理解图谱（场景分割/行为识别）为后续增强项。

### 11.8 统一流水线增强：双通道UI + 聚合注入 + 视频理解（✅ 2026-10-07）

用户指示"依次执行"三项优化：

**① 前端双通道 UI（client/web/training_dashboard.html）**：模型第一视角区升级——左侧原始画面（截屏）+ 右侧认知处理通道（识别/理解/事件/图谱/注入/YOLO/确认概念 7 行字段，4s 同步轮询 /api/vision/perception）。

**② 注入链增强（dashboard.py _vision_worker + dashboard_vision.accumulate）**：跨帧置信度聚合——同一物体**连续出现 ≥2 帧且平均置信度 ≥0.25 才进入注入概念**（模型"确认"后注入认知，单帧低置信度视为噪声——tv 0.29 单帧不再误注入，连续两帧聚合 0.30 才注入）。

**③ 视频理解图谱增强（dashboard_vision.scene_switch/behavior_event）**：
- 场景分割：帧能量跳变 ≥35% → "场景切换(变化率X.XX)"事件（轻量版）
- 行为识别（规则式）：人+设备共现 → "人 正在 使用 电视"；人进入/离开视野事件
- 事件链 = 时序出现/消失 + 场景切换 + 行为事件（_vision_state.events 合并展示）

**验证**：
- 扩展单元验证 ALL_PASS（tmp/verify_vision_pipeline.py）：聚合（单帧不注入→两帧 0.30 注入→消失衰减）、场景分割（能量 50→80 跳变 60%→切换 True）、行为（使用/进入/离开）、语义/时序/图谱回归
- 架构审查：**0 ERROR / 0 WARNING / 0 CRITICAL**（dashboard.py=1000 行边界达标、dashboard_vision.py=205 行）
- **计划任务恢复**：本次执行中 TiandaoSystemService 被发现 **Disabled**（LastTaskResult=0xFFFFFFFF 上次启动失败）→ Enable + Start 恢复（系统常驻能力修复）

### 11.9 帧源统一：屏幕识别为主 + 真实 source 标记（✅ 2026-10-07）

**用户发现**："左侧画面是屏幕，但识别为什么还是'等待视觉输入'？摄像头识别呢？"

**根因**：worker 的 `_get_camera_frame` 摄像头帧黑帧阈值 std≥6 太松——灰噪声帧（std 6~15、无真实内容）通过检测并被 worker 拿去识别 → 空结果；而画面（snapshot）走屏幕截屏——**两边不同步**（画面=屏幕、识别=灰帧）。

**修复**（dashboard.py）：
1. 摄像头帧阈值 **std≥6 → std≥18**（明显内容才采用——灰噪声帧拦截）
2. `_get_camera_frame` 返回 **(frame, source)**——真实帧源标记（camera/screen）——API 显示真实来源（不再误导显示 "camera" 实际是灰帧）
3. 摄像头无效（黑帧/灰帧）→ 屏幕截屏兜底——**worker 与第一视角画面一致**（模型"看到"的就是屏幕内容）

**验证**：
- API 实证：`vision.source=screen`（真实标记）、`objects=[tv 0.29]`（识别屏幕真实内容——之前灰帧空结果）、snapshot source=screen（画面一致）
- ImageGrab OK (3072,1920)——服务进程 SessionId=1（用户活动会话，桌面句柄可用）
- 架构审查：**0 ERROR / 0 WARNING**（dashboard.py=999 行）

**摄像头识别现状（诚实）**：XiaoMi WebCam DShow 黑帧（物理快门/驱动兼容缺口——用户拒绝换摄像头/UGREEN 已定论）——**摄像头当前拿不到真实画面**——**视觉通道=屏幕**（模型通过屏幕"看"）——硬件解决（换摄像头/修驱动）后才可能有摄像头识别。当前识别到 tv 0.29 为单帧低置信度（聚合未达标不注入——②设计如此）。

### 11.10 摄像头白天复测：硬件正常，黑帧=环境光照（✅ 2026-10-07 修正）

**用户要求**白天重新测试摄像头（推翻此前"物理快门/驱动"猜测）。

**铁证**（python-sdk 直接 cv2 测试——服务同解释器）：

| 后端 | 结果 | 帧统计 |
|---|---|---|
| DSHOW（cv2.CAP_DSHOW） | **15/15 帧全部有效** | std=50、mean=89、640×480 |
| MSMF（cv2.CAP_MSMF） | **15/15 帧全部有效** | 同左 |

**实拍画面**（tmp/cam_day.jpg 读图确认）：老旧房间真实画面——斑驳墙面/霉斑/木门/窗户/木梯/鞋架/杂物——**摄像头输出的是真实世界画面**。

**结论（修正）**：黑帧根因 = **环境光照不足**（夜晚暗光——消费级摄像头低照度增益不足 → 输出近黑帧）——**不是驱动问题、不是物理快门损坏**（此前猜测推翻）。白天光照充足 → 摄像头完全正常（DShow/MSMF 双后端有效）。

**服务采集链现状（诚实）**：worker 视觉源 `source=screen`（屏幕识别正常：tv 0.27"包含电视的场景"）——**摄像头帧未汇入视觉流水线**：CAMERA_EYE 帧缓冲空（_last_frame/_frame_buffer=None）、感知池 /api/console/vision 返回"帧格式不适用"——虚拟屏初始化"捕获源: camera"（白天有效帧在虚拟屏内部）——**worker 未接虚拟屏帧**。接入修复（读虚拟屏帧/修感知池采集）为下一步待办。

**测试副作用（记录）**：verify_camera.py 直接 cv2 打开摄像头期间服务 watchdog 重启（PID 24560→10524）——疑似与虚拟屏摄像头独占冲突（UVC 多进程访问不稳定）——**后续验证避免直接开摄像头，用 API**。

### 11.10.1 摄像头直采接入 worker（✅ 2026-10-07 实证 source=camera）

**目标**：让 worker 视觉源从屏幕切到摄像头（模型"感知"真实世界画面——白天有效帧）。

**路径探查结论（诚实）**：虚拟屏 STATE 路径不通——`handlers.STATE["virtual_screen"]` 是认知循环处理器的 `VirtualScreen`（processor.py:37，无 `get_screen_state()`/camera 捕获）——与 `VirtualScreenInterface`（screen_capture/interface.py，source=camera）是**两个不同类**；VirtualScreenInterface 实例由装配动态创建（无单例/注册表可查）——**此路不通**。

**最终方案**：worker `_get_camera_frame()` 第 3 级改为**摄像头直采**（`open_camera_silently(0)` → read → release；std≥18 检测；失败回退屏幕截屏）——不依赖装配、不重开常驻摄像头（每帧开关）。

**实证**（2026-10-07 12:26，白天）：`/api/vision/perception` 返回 **source=camera**（摄像头帧进入 worker——非黑帧）——**摄像头直采接入生效**。`objects` 空（understand="未识别到典型物体"）为**正常**——摄像头对房间实景（斑驳墙/木门/鞋架/杂物）——非 COCO 80 类目标。

**代价与后续**：worker 每 4s 开/关一次摄像头（UVC 反复开关——时序/磨损风险——后续优化为常开复用）；屏幕识别+聚合注入不受影响（tv 0.48 + agg 触发实证）。dashboard.py 经压缩 988 行达标（架构审查 0 WARNING）。

### 11.10.14 观察窗记录（方案①落地后，2026-10-08 11:32→11:49）

**基线**：12632（11:28 启动，崩后自愈）；观察窗 11:32→11:49（17 分钟）。

**结果**：服务 15912（11:36 启动，存活 13.3 分钟）——感知 tick#100/101 持续（laptop/tv，YOLO 活跃）；近 90 分钟仅 1 次崩溃（11:27——11:36 后无崩）；双 main（35000+15912 同一秒）+ 双 watchdog 换批（11:46）仍并存但未引发崩溃。

**初步结论**：服务持续可用（自愈循环）；方案①串行化后崩溃频率下降迹象（13 分钟无崩 vs 上午 6 分钟周期）；并发启动=概率性崩溃诱因（非必然）。样本小，需更长窗确认。