# P289 CNP 中央神经处理器 阶段0：神经数据流图 IR + CAL neuromorphic 后端预留

> 日期：2026-09-14 | 状态：**已落地并验证** | 关联：P206（§3.2 CPU 跑 LIF/STDP/SNN 家底）、P243/P247（尖峰网络脑区接入）、P120（算力抽象层 CAL）

## 一、起因

P206 家底盘点的落点之一：全脑 17/22 脑区在 CPU/XPU 上以 **LIF + STDP + 尖峰**张量算子运行，要
"下沉"到神经形态硬件（FPGA / 模拟 / 存算一体 / 参考芯片），必须先有一层**与执行后端解耦的中间表示**——
显式刻画「神经元节点（阈值/衰减/步数）+ 突触边（权重形状）+ 脑区连接图」。

阶段0目标（纯软件、零硬件依赖、可直接验证）：
1. 把现有全脑的神经原语抽成一份**硬件可映射的神经数据流图 IR**；
2. 预留 CAL 的 `neuromorphic` 后端接口。

## 二、方案

### 2.1 IR 设计（`neural_graph_ir.py`）

纯数据结构，**无 torch 依赖**，可 JSON 序列化；形状向下兼容 compute 侧 `ComputationGraph`（节点 `{id,type,params}` / 边 `{from,to,type}`）与 `ArchitectureDecoder`（指令 `{op,target,sources,params}`）。

| 节点 kind | 含义 | 关键参数 |
|---|---|---|
| `region` | 脑区锚点（信号流枢纽） | module_id / python_path / device_hint |
| `lif` | LIF 神经元 | input_dim / threshold / decay / reset_value |
| `adaptive_lif` | 自适应阈值 LIF | 同上 |
| `spike_encoder` | 脉冲编码器 | dim / steps / threshold / decay / firing_mode |
| `stdp` | STDP 学习规则 | tau_pre / tau_post / a_plus / a_minus |
| `spiking_model` | 脉冲网络模型 | 由 kwargs 透传 |
| `liquid` | 液态神经元系统 | n_neurons / n_input / tau_base / inh_strength |

边类型：`synapse`（突触权重通路）/ `data_flow`（脑区数据流）/ `feedback`（反馈回路）。
能力：`stats()` / `validate()`（errors+warnings+悬空边+孤立节点）/ `to_dict`·`from_dict` / `save`·`load` / `fingerprint()`（sha256[:16]）/ `to_instructions()`。

### 2.2 构建器（`neural_graph_builder.py`，配置驱动、零硬编码）

数据源全部为既有配置，不新增/不改写：

- `configs/brain_regions/_index.yaml`：脑区分片、融合点、反馈回路
- `configs/brain_regions/*.yaml`：各脑区组件 + `wiring(input_sources/output_targets)`
- `configs/brain_trainable_components.yaml`：可训练组件（含 LIF/STDP/Spiking/Liquid 原语 kwargs）
- `configs/sensory/spike_encoding.yaml`：按模态的脉冲编码器参数

**命名口径（如实标注，不臆造）**：脑区存在两套词表且**无权威映射**——

- A) `brain_regions` 分片键（29 个：language/vision/memory/…）
- B) 可训练组件的 `brain_region`（16 个「系统」名：sensory_input/neuron_foundation/…）

（唯一存在的 `region_id_mapping`（cognitive_matrix_assembly.yaml，region→BR1..BR17）仅被 `consciousness_sync_engine.py` 消费，并非跨词表权威映射。）
构建器**同时保留两套词表**，在节点/区域的 `source`/`params` 中记录 `provenance`，不合成假映射。

### 2.3 后端占位（`backend.py`）

`NeuromorphicBackend`（`IMPLEMENTED=False`）：`capabilities()` / `supports(kind)` / `compile(graph)` / `run()`。
占位阶段不执行任何硬件操作，但 `compile()` 做**真实的静态映射规划**（IR 校验 + 原语支持性核对 + 指纹），
产物可被上层检查；`run()` 按 L8 返回 None。

### 2.4 CAL 预留（`compute_abstraction.py` + `compute_capability_registry.yaml`）

- 注册设备 `cnp_neuromorphic`（`backend: neuromorphic`，`status: simulated`）；
- 新增算子偏好 `lif_step / stdp_update / snn_forward → [cnp_neuromorphic, cpu_primary]`；
- 新增 `list_reserved_backends()`（含模块级便捷函数）：列出非 torch 调度后端。

**不变量遵守**：CAL 为 torch 调度层，运行时探测将非 (xpu/cuda/mps) 后端强制置 `offline`——`cnp_neuromorphic`
不会被 `get_best_device` 选中（`test_non_torch_backend_not_selected` 保持绿）。

## 三、验证结果

构建全脑 IR（真实配置，`PYTHONPATH=src`）：

```
ROOT C:\Users\17880\Desktop\Tiandao-system
node_count 51 | edge_count 76 | region_count 36 | primitive_count 15 | mappable_count 51
nodes_by_kind {region:36, spike_encoder:7, spiking_model:2, lif:3, adaptive_lif:1, stdp:1, liquid:1}
edges_by_type {data_flow:70, feedback:6}
validate {ok:true, errors:[], warnings:["1 个孤立节点（无任何连接）"], orphan_nodes:["region::sensory"]}
fingerprint 4dfd1ab07815e31e
```

后端静态映射规划：

```
compile(graph): target=neuromorphic, implemented=false, node_count=51,
                primitive_count=15, mappable_primitives=15,
                unsupported_kinds=[], validate_ok=true, fingerprint=4dfd1ab07815e31e
```

CAL 预留后端（非 active，符合「检测≠可用」）：

```
list_reserved_backends() → [npu_intel(npu,offline), cnp_neuromorphic(neuromorphic,offline)]
get_best_device('lif_step')  → intel_arc_130t （回退 torch 设备）
get_best_device('snn_forward') → intel_arc_130t
```

测试（`test_neuromorphic_ir.py` 10 项 + 既有 `test_compute_abstraction_probe.py` 3 项）：

```
13 passed in 5.08s
```

覆盖：装配有节点/有边、`validate().ok=true`、构建确定性（两次指纹一致）、dict 往返保指纹、
save/load 往返（缺失文件返回 None）、指令形状对齐、原语分类规则、`compile()` 规划、CAL 预留后端非 active、脉冲算子回退 torch 设备。

## 四、已知限制与下一步

1. **边权形状（weight_shape）暂缺**：配置层不暴露跨脑区权重形状，边目前留空；后续需从组件 `input_dim/output_dim` 推导（届时标注 `weight_shape_inferred`）。
2. `region::sensory` 为孤立节点（该分片无 wiring）——如实反映配置现状，非缺陷。
3. `compile()` 目前仅产出静态规划，**不产出可执行产物**；阶段1（FPGA/CGRA）落地真实编译。
4. 两套脑区词表未打通——需上层（assembly 层）确定权威口径后再补映射，本层不臆造。

## 五、产物

- `src/common/L4_0_engines/hardware/neuromorphic/neural_graph_ir.py` —— 神经数据流图 IR（新）
- `src/common/L4_0_engines/hardware/neuromorphic/neural_graph_builder.py` —— 配置驱动构建器（新）
- `src/common/L4_0_engines/hardware/neuromorphic/backend.py` —— 神经形态后端占位（新）
- `src/common/L4_0_engines/hardware/neuromorphic/__init__.py` —— 包导出（新）
- `src/common/L4_0_engines/hardware/compute_abstraction.py` —— 新增 `list_reserved_backends()`（改）
- `configs/compute_capability_registry.yaml` —— 新增 `cnp_neuromorphic` 设备 + 脉冲算子偏好（改）
- `tests/common/L4_0_engines/hardware/test_neuromorphic_ir.py` —— 专项测试（新）
- 验证方式：`.venv\Scripts\python.exe -m pytest tests/common/L4_0_engines/hardware/ -v`（`PYTHONPATH=src`）
