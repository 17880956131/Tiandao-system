# ABot-World 专项集成文档

> **版本**: v1.0
> **日期**: 2026-07-13
> **状态**: 🟡 待评审
> **源码位置**: [services/third_party/ABot-World-main](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main)

> **注意**：本文档引用的 `services/third_party/ABot-World-main` 目录当前不存在。
> ABot-World 集成暂未实现，本文档为规划参考。

---

## 一、ABot-World 技术剖析

### 1.1 架构概览

ABot-World 是高德视觉团队（AMAP CVLab）开源的**实时交互式世界模拟器**，核心架构为：

```
输入层（动作 + 参考图像）
    ↓
条件编码器（文本 + 动作 + 参考帧）
    ↓
因果扩散模型（Wan 2.2 + Causal Forcing）
    ↓
KV Cache 流式推理
    ↓
VAE 解码（taew2_2 / Wan2.2）
    ↓
输出层（720P 视频帧，16 FPS）
```

### 1.2 核心组件分解

#### 1.2.1 因果注意力机制（[causal_model.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/wan/modules/causal_model.py)）

这是 ABot-World 最核心的技术创新：

| 组件 | 功能 | 关键设计 |
|---|---|---|
| `CausalWanSelfAttention` | 因果自注意力 | 支持训练/推理双路径，训练用 flex_attention + block_mask，推理用显式 KV cache |
| `causal_rope_apply` | 因果 RoPE | 在时间维上加入起始帧偏移，支持推理时逐帧累积 |
| `relative_rope_apply` | 相对 RoPE | KV-cache 推理时保持窗口内坐标稳定，避免绝对位置漂移 |
| `_REL_ROPE_CACHE_ENABLED` | 快速相对路径 | 缓存 post-RoPE 视频键，每步只 re-rope 新块的 query |

**关键优化 E**（第 202-217 行）：在相对 RoPE KV-cache 路径中，缓存 post-RoPE 的视频键，每步只对新块的 query 做 re-rope，而不是对整个可见窗口重算。这依赖于 RoPE 注意力 logit 只依赖 query-key 位置差的特性。

#### 1.2.2 流式推理管线（[causal_inference.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/pipeline/causal_inference.py)）

```python
# 关键接口
class CausalInferencePipeline(torch.nn.Module):
    def set_prompts(self, text_prompts):     # 设置文本条件
    def set_ref_latent_mask_from_exists_paths(self, ref_dir):  # 设置参考图像（5视角：前/后/左/右/顶）
    def set_first_frame_latent(self, ref_image_path):  # 设置首帧
    def set_act(self, keys_dict):            # 设置动作（WASD+IJKL）
    def reset_stream(self):                  # 重置流状态
    def generate_next_block(self, noise_block):  # 生成下一块（流式核心）
    def decode_block_and_write(self, latents_block, writer):  # 解码并写入
```

**动作条件格式**（第 284-299 行）：
```python
# 8维动作向量：W, A, S, D, I, J, K, L
# 扩展为 [1, 8*4, F, 480, 832] 张量注入扩散过程
```

#### 1.2.3 模型权重与配置（[default_config.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/configs/default_config.yaml)）

```yaml
vae_type: "taew2_2"          # VAE 类型
use_fp8_gemm: true           # 启用 FP8 GEMM
quant_type: "fp8-per-token"  # 量化类型（关键：降低显存）
```

#### 1.2.4 量化模块（[quantizer/](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/quantizer/)）

支持多种量化类型：
- FP8 系列：`fp8-per-token`（默认）、`fp8-per-block`、`fp8-per-channel`
- INT8 系列：`int8-triton`、`int8-sgl`、`int8-vllm`
- 混合精度：`mxfp4`、`mxfp6`、`nvfp4`

**量化是 ABot-World 能跑在单 GPU 上的关键**：
- FP8-per-token 量化将权重和激活压缩到 8 位
- 配合 Helios 优化的 Triton RoPE 和归一化 kernel
- 实测 19GB 显存即可运行 720P/16FPS

### 1.3 性能指标

| 指标 | 值 | 备注 |
|---|---|---|
| 分辨率 | 720P (832×480) | STREAM_WIDTH × STREAM_HEIGHT |
| 帧率 | 16 FPS | 每块 4 帧 × 每帧 4 个子帧 |
| 延迟 | 1.2 秒 | 首帧生成延迟 |
| 显存 | 19 GB | RTX 5090，FP8-per-token 量化 |
| 模型规模 | 5.27B | 蒸馏后的因果学生模型 |
| 训练数据 | 500 小时 | 带精确动作标注的视频（即将开源） |

### 1.4 核心创新点

1. **LongForcing 训练**：在推演过程中动态扩展新场景与新动作，避免场景锁定
2. **相对 RoPE + 快速缓存**：支持无限时序推理，避免绝对位置漂移
3. **FP8 量化**：显著降低显存占用，实现端侧部署
4. **动作驱动控制**：实时响应 WASD 操作，支持连续探索

---

## 二、天道系统瓶颈分析

基于对 ABot-World 的技术剖析，结合天道系统现状，识别以下关键瓶颈：

### 2.1 世界模型实时性瓶颈

| 维度 | 天道现状 | ABot-World 水平 | 差距 |
|---|---|---|---|
| 端侧部署 | 系统级定位，无明确端侧方案 | 5B 模型 + 19GB 显存即可跑通 | 缺乏轻量级端侧子模型 |
| 实时帧率 | 无明确实时目标 | 16 FPS @ 720P | 需验证天道世界模型能否达到实时 |
| 量化支持 | 无专门量化模块 | FP8/INT8 多量化策略 | 需补全量化基础设施 |
| 流式推理 | `ClosedLoopWorldModel` 有概念，但无 KV cache 实现 | 成熟的相对 RoPE + KV cache | 需实现流式推理管线 |

### 2.2 推理-世界模型闭环瓶颈

天道的 `DeepThinkingEngine`（[thinking/engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/thinking/engine.py)）有 MCTS 规划能力，但：

1. **MCTS 的 Simulation 阶段是启发式打分**，而非调用世界模型做真实状态推演
2. **推理和世界模型之间是弱耦合**，无强闭环反馈
3. **动作空间定义不统一**，与世界模型的接口不标准化

### 2.3 多模态输入瓶颈

ABot-World 支持：
- 文本条件（prompt）
- 参考图像（5视角）
- 首帧图像
- 动作指令（WASD+IJKL）

天道的世界模型组件（[world_model/](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/world_model/)）虽有多种变体，但：

1. **多模态条件融合能力不足**
2. **动作驱动控制机制不完善**
3. **缺乏参考帧引导的生成能力**

### 2.4 工程化瓶颈

| 维度 | 天道现状 | ABot-World 水平 |
|---|---|---|
| KV Cache | 无专门实现 | 成熟的相对 RoPE + KV cache + 快速路径 |
| 显存管理 | 无专门优化 | `DynamicSwapInstaller`、`move_model_to_device_with_memory_preservation` |
| 量化基础设施 | 无 | 完整的 FP8/INT8 量化管线 |
| 推理性能监控 | 无专门工具 | `_stream_block_diffusion_times`、`_stream_block_decode_times`、内存采样 |

---

## 三、专项集成方案

### 3.1 集成目标

将 ABot-World 作为天道系统的**外部世界模型参照实现**，验证并补强天道在以下方面的能力：

1. **实时世界推演**：验证天道能否在单 GPU 上达到实时帧率
2. **动作驱动控制**：建立标准化的动作-世界交互接口
3. **推理-世界闭环**：实现 MCTS + 世界模型的强闭环
4. **量化与优化**：引入 FP8 量化，降低部署门槛

### 3.2 集成路径

```
Phase 0: 基础设施准备
    ↓
Phase 1: ABot-World 适配与封装（作为外部参照）
    ↓
Phase 2: 天道世界模型实时化改造
    ↓
Phase 3: 推理-世界闭环实现
    ↓
Phase 4: 量化与端侧部署优化
    ↓
Phase 5: 集成验证与对比评测
```

### 3.3 Phase 0：基础设施准备

**Files:**
- Modify: `src/common/L2_0_tools/quantization/__init__.py`（新增量化模块入口）
- Create: `src/common/L2_0_tools/quantization/fp8_quantizer.py`（FP8 量化工具，≤500 行）
- Create: `src/common/L2_0_tools/memory/__init__.py`（内存管理工具入口）
- Create: `src/common/L2_0_tools/memory/gpu_memory.py`（GPU 内存管理，≤500 行）

**动作**：
1. 从 ABot-World 的 [quantizer/](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/quantizer/) 提炼通用 FP8 量化接口
2. 从 ABot-World 的 [utils/memory.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/utils/memory.py) 提炼 GPU 内存管理工具
3. 建立量化类型注册表，支持动态切换量化策略

**验证**：
- FP8 量化后模型大小减少 ≥40%
- GPU 内存管理工具能正确获取/释放显存

### 3.4 Phase 1：ABot-World 适配与封装

**Files:**
- Create: `services/third_party/ABot-World-main/adapter/__init__.py`（适配层入口）
- Create: `services/third_party/ABot-World-main/adapter/tiandao_adapter.py`（天道适配器，≤500 行）
- Create: `services/third_party/ABot-World-main/adapter/action_mapper.py`（动作映射器，≤200 行）

**动作**：
1. 创建 `ABotWorldAdapter` 类，将 ABot-World 的 `CausalInferencePipeline` 封装为天道标准接口
2. 实现 `set_prompts()`、`set_action()`、`generate_next_block()`、`decode_block()` 等标准化方法
3. 创建动作映射器，将天道的动作空间映射到 ABot-World 的 WASD+IJKL 格式
4. 实现参考帧加载与编码逻辑

**接口设计**：
```python
class ABotWorldAdapter:
    def __init__(self, device=None):
        # 初始化 ABot-World pipeline
    
    def set_prompts(self, prompts: List[str]):
        # 设置文本条件
    
    def set_reference_frames(self, frames: Dict[str, str]):
        # 设置参考帧（前/后/左/右/顶）
    
    def set_first_frame(self, image_path: str):
        # 设置首帧
    
    def set_action(self, action: Dict[str, bool]):
        # 设置动作
    
    def generate_next_block(self) -> torch.Tensor:
        # 生成下一帧块（latent 空间）
    
    def decode_block(self, latents: torch.Tensor) -> np.ndarray:
        # 解码为像素空间
    
    def reset(self):
        # 重置状态
```

**验证**：
- 适配器能正确加载 ABot-World 模型
- 能响应动作输入并生成连续视频
- 生成帧率 ≥10 FPS（端侧）

### 3.5 Phase 2：天道世界模型实时化改造

**Files:**
- Modify: `src/common/L4_1_models/world_model/models/closed/loop/world/model.py`（添加流式推理）
- Create: `src\common\L2_0_tools\kv_cache.py`（KV cache 实现，≤500 行）
- Modify: `src/common/L4_1_models/world_model/component_set/cognitive/causal/reasoning.py`（添加因果推理支持）

**动作**：
1. 为 `ClosedLoopWorldModel` 添加 KV cache 流式推理能力（参考 ABot-World 的相对 RoPE + KV cache 设计）
2. 实现 `generate_next_frame()` 方法，支持逐帧增量生成
3. 添加动作条件注入机制（参考 ABot-World 的 `set_act()`）
4. 引入 FP8 量化，降低显存占用

**关键设计**：
- 采用相对 RoPE 避免绝对位置漂移
- 实现 KV cache 的窗口管理和淘汰策略
- 支持动作条件的时间对齐注入

**验证**：
- 流式推理时显存稳定，无持续增长
- 逐帧生成延迟 ≤ 100ms
- 生成 100 帧后无明显质量衰减

### 3.6 Phase 3：推理-世界闭环实现

**Files:**
- Modify: `src/common/L3_0_base/models_cognitive/thinking/engine.py`（MCTS Simulation 阶段接入世界模型）
- Create: `src/common/L3_0_base/models_cognitive/thinking/world_model_simulator.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（世界模型模拟器，≤300 行）
- Modify: `configs/model/cognitive/cognitive_matrix_assembly.yaml`（添加世界模型模拟器组件）

**动作**：
1. 将 `DeepThinkingEngine.mcts_plan()` 的 Simulation 阶段从启发式打分升级为调用世界模型做真实状态推演
2. 创建 `WorldModelSimulator` 类，封装世界模型的状态推演接口
3. 实现"推理→世界模型模拟→验证→修正"的强闭环
4. 将 ABot-World 适配器作为可选的外部世界模型接入闭环

**验证**：
- 长链推理（≥5 步）结论一致性提升 ≥15%
- MCTS 搜索效率提升（平均搜索节点数减少 ≥30%）
- 闭环能正确处理动作反馈和状态更新

### 3.7 Phase 4：量化与端侧部署优化

**Files:**
- Modify: `src/common/L4_1_models/matrix/core.py`（添加量化支持）
- Create: `src/common/L4_1_models/matrix/quantization.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（矩阵量化工具，≤300 行）
- Modify: `configs/model_config.yaml`（添加量化配置项）

**动作**：
1. 为 `CognitiveMatrixCore` 添加 FP8 量化支持
2. 实现量化矩阵的前向/后向传播
3. 优化内存管理，支持动态显存分配
4. 建立端侧部署配置模板（5B 量级模型）

**验证**：
- 量化后模型显存占用减少 ≥40%
- 推理速度提升 ≥20%
- 端侧（RTX 5090）能稳定运行 ≥10 FPS

### 3.8 Phase 5：集成验证与对比评测

**Files:**
- Create: `tests/common/L4_1_models/world_model/test_abit_world_integration.py`（集成测试）
- Create: `tests/common/L3_0_base/models_cognitive/thinking/test_world_model_closed_loop.py`（闭环测试）
- Create: `benchmarks/world_model_realtime_benchmark.py`（实时性基准测试）

**动作**：
1. 运行 ABot-World 适配器集成测试
2. 运行推理-世界闭环测试
3. 运行实时性基准测试，对比天道世界模型与 ABot-World 的性能
4. 生成对比报告，包含帧率、延迟、显存占用、推理质量等指标

**验证指标**：
| 指标 | 目标值 |
|---|---|
| 端侧帧率 | ≥10 FPS @ 720P |
| 端侧延迟 | ≤1.5 秒 |
| 显存占用 | ≤24 GB（RTX 5090） |
| 长链推理一致性 | ≥85%（5 步） |
| MCTS 搜索效率提升 | ≥30% |

---

## 四、关键技术借鉴点

### 4.1 相对 RoPE（ABot-World → 天道）

ABot-World 的 `relative_rope_apply`（第 135-167 行）是实现无限时序推理的关键：

```python
# 核心思路：在 KV-cache 推理时，保持窗口内帧的局部坐标稳定
# 而不是使用无限增长的绝对帧号
relative_rope_apply(x, grid_sizes, freqs, frame_indices=None)
```

天道的世界模型需要实现类似机制，避免长时间推理时的位置漂移。

### 4.2 FP8 量化（ABot-World → 天道）

ABot-World 的量化管线（[quantizer/](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/quantizer/)）支持多种量化策略，核心是 `fp8-per-token`：

```python
# 每 token 独立量化，精度损失最小
quant_type: "fp8-per-token"
```

天道需要引入 FP8 量化，降低端侧部署门槛。

### 4.3 动作条件注入（ABot-World → 天道）

ABot-World 的 `set_act()`（第 284-299 行）展示了如何将离散动作转化为连续条件注入扩散过程：

```python
# 8维动作向量扩展为时空张量
action → [1, 8*4, F, 480, 832] → 注入 diffusion
```

天道需要建立类似的动作-世界交互机制。

---

## 五、风险与应对

| 风险 | 概率 | 影响 | 应对策略 |
|---|---|---|---|
| ABot-World 模型权重未开源 | 低（已在 ModelScope/HuggingFace） | 高 | 提前下载权重，建立本地缓存 |
| 量化引入精度损失 | 中 | 中 | 建立量化精度评估流程，支持动态切换量化策略 |
| 流式推理引入状态漂移 | 中 | 高 | 实现相对 RoPE 和 KV cache 窗口管理 |
| 推理-世界闭环引入延迟 | 高 | 中 | 实现异步推理和结果缓冲，优化模拟器接口 |
| 端侧部署硬件要求高 | 中 | 中 | 建立多分辨率/多帧率配置，支持降级运行 |

---

## 六、触发条件与决策树

```
监测外部趋势 + 内部需求
│
├─ 仅关注、无投入需求 ────────────→ 停在共识基线（本章分析）
│
├─ 决定主动布局 ──────────────────→ 执行 Phase 0（基础设施）→ Phase 1（ABot-World 适配）
│                                     │
│                                     ├─ Phase 1 验证通过 → Phase 2（天道世界模型实时化）
│                                     │       │
│                                     │       ├─ Phase 2 验证通过 → Phase 3（推理-世界闭环）
│                                     │       │       │
│                                     │       │       ├─ Phase 3 验证通过 → Phase 4（量化优化）
│                                     │       │       │       │
│                                     │       │       │       └─ Phase 4 验证通过 → Phase 5（集成评测）
│                                     │       │       │
│                                     │       │       └─ 闭环延迟过高 → 优化异步推理/降级策略
│                                     │       │
│                                     │       └─ 实时性未达标 → 调整模型规模/量化策略/分辨率
│                                     │
│                                     └─ ABot-World 适配失败 → 评估替代方案（如 Wan 2.2 直接集成）
│
└─ 趋势证伪（纯 scaling 重新领先）──→ 冻结 Phase 1+，保留已交付能力，回归主线
```

---

## 七、度量与验证

### 7.1 合规验证命令

```bash
# 语法检查
python -m py_compile src/common/L2_0_tools/quantization/fp8_quantizer.py
python -m py_compile src/common/L2_0_tools/memory/gpu_memory.py

# 导入测试
python -c "from common.L2_0_tools.quantization import FP8Quantizer; print('OK')"
python -c "from common.L2_0_tools.memory import gpu_memory; print('OK')"

# 集成验证
python tests/common/L4_1_models/world_model/test_abit_world_integration.py
python tests/common/L3_0_base/models_cognitive/thinking/test_world_model_closed_loop.py

# 实时性基准测试
python benchmarks/world_model_realtime_benchmark.py
```

### 7.2 关键指标

| 阶段 | 指标 | 目标值 |
|---|---|---|
| Phase 0 | 量化后模型大小减少 | ≥40% |
| Phase 1 | 适配器生成帧率 | ≥10 FPS |
| Phase 2 | 逐帧生成延迟 | ≤100ms |
| Phase 3 | 长链推理一致性提升 | ≥15% |
| Phase 4 | 端侧显存占用 | ≤24 GB |
| Phase 5 | MCTS 搜索效率提升 | ≥30% |

---

## 八、版本历史

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0 | 2026-07-13 | 初始版本，包含 ABot-World 技术剖析、天道系统瓶颈分析、五阶段集成方案、关键技术借鉴点、风险与应对、决策树、度量与验证 |

---

**附录：ABot-World 关键文件清单**

| 文件 | 功能 | 关键行数 |
|---|---|---|
| [causal_model.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/wan/modules/causal_model.py) | 因果注意力 + 相对 RoPE + KV cache | ~1100 行 |
| [causal_inference.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/pipeline/causal_inference.py) | 流式推理管线 + 动作条件注入 | ~820 行 |
| [model.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/wan/modules/model.py) | Wan 2.2 核心模型 + RoPE | ~200 行（截断） |
| [quantizer/](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/quantizer/) | FP8/INT8 量化管线 | ~10 个文件 |
| [memory.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/utils/memory.py) | GPU 内存管理 | ~50 行 |
| [inference.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/scripts/inference.py) | 离线流式推理脚本 | ~460 行 |
