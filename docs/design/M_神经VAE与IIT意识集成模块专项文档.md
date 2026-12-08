# 神经 VAE 与 IIT 意识集成模块专项文档

> 状态：🟢 已文档化（模块已实现并通过 P45 算法验证）
> 日期：2026-08-11（文档补齐，对账表 🟡→🟢）
> 代码位置：`src/common/L4_1_models/neuro/vae.py`（NeuroVAE）+ `src/common/L4_1_models/iit_integration.py`（IIT 重导出，真实实现在 `L3_0_base/models_cognitive/iit_integration.py`）
> 关联：P45 未验证算法验证（R7 IIT 壳修复）

---

# 一、神经 VAE（NeuroVAE）

## 1.1 设计原理

论文参照：**NeuroFlow (Mai et al.)** 神经活动变分自编码器——把脑成像（fMRI 体素）压缩为潜在语义空间：

- **fMRI Encoder**：体素 → MLP 投影 → Transformer（因果注意力）→ μ, logσ²；
- **Decoder**：z → fMRI 重建；
- **视觉对齐**（可选）：z 须能预测 CLIP 视觉嵌入——潜在空间与视觉语义对齐（语义一致性约束）。

**损失**：`L = L_recon(fMRI, fMRÎ) + β·KL(μ,σ) + γ·L_visual(z, zᵥ)`

## 1.2 代码结构

| 成员 | 说明 |
|---|---|
| `NeuroVAE(config)` | 配置 `NeuroVAEConfig`：`voxel_dim/hidden_dim/latent_dim/transformer_heads/transformer_depth/use_visual_alignment/visual_dim/kl_beta/visual_gamma` |
| `encode(x_voxel)` | 体素 → (μ, logvar, h) |
| `reparameterize(μ, logvar)` | 重参数化采样 |
| `decode(z)` / `predict_visual(z)` | 重建 / 视觉对齐预测 |
| `forward(x, return_all)` | 完整前向；(recon, μ, logvar) 或 +z+visual_pred |
| `forward_deterministic(x)` | 确定性前向（decode(μ)，推理用） |
| `compute_loss(x, visual_gt)` | 训练损失 + latent 统计（mu_norm/logvar_mean） |
| `_encode_numpy/_decode_numpy` | numpy 推理接口 |

## 1.3 使用方法

```python
from common.L4_1_models.neuro.vae import NeuroVAE
from common.L1_0_definitions.types.neuro.neuro_vae_types import NeuroVAEConfig

vae = NeuroVAE(NeuroVAEConfig(voxel_dim=1024, latent_dim=64,
                              use_visual_alignment=True, visual_dim=512))
x = torch.randn(4, 1024)          # fMRI 体素批次
recon, mu, logvar = vae(x)
v_gt = torch.randn(4, 512)        # CLIP 视觉嵌入（可选）
loss, info = vae.compute_loss(x, visual_gt=v_gt)
z = vae.forward_deterministic(x)  # 推理确定性编码
```

## 1.4 验证状态
- P45 算法验证通过；纯 torch 实现，可接训练反传；
- 上游：脑区神经活动编码链路（fMRI 类输入降级为空数组不 crash）。

---

# 二、IIT 意识集成（整合信息理论）

## 2.1 设计原理

**IIT（Integrated Information Theory，Tononi）**——意识 = 系统整合信息量 Φ。系统状态矩阵的不可约性越高（Φ 越大），意识水平越高：

- **PhiComputer**：几何/随机/高斯多种 Φ 计算方法；
- **MIPSearcher**：最小信息分割（Minimum Information Partition）搜索——找破坏整合的最优分割；
- **GNNPhiEstimator**：图神经网络近似 Φ（大系统加速）；
- **CognitiveMatrixIIT**：意识矩阵主类——维护状态矩阵 + 计算 Φ + 意识水平分级。

## 2.2 代码结构

| 成员 | 说明 |
|---|---|
| `PhiComputer(max_nodes)` | `compute_phi_geometric/stochastic/gaussian/geometric_mixture/all/standard` |
| `MIPSearcher(pc, method)` | 分割搜索（HEURISTIC 等）→ 最小 Φ 分割；`get_stats()` |
| `GNNPhiEstimator(input_dim, hidden_dim)` | GNN 近似估计；`load()`；`get_stats()` |
| `CognitiveMatrixIIT(n_nodes, partition_method)` | 主类：`update_from_agent_state(mental_state, concepts, memories)`、`compute_phi(...)`、`get_consciousness_level()`（意识水平分级）、`get_phi_trajectory()`、`get_stats()` |
| `get_iit_integration(entity_dim, time_steps, tau)` | **工厂函数**（`_system_mount.yaml` init_method 入口）→ SimpleNamespace 含全部组件 |

## 2.3 使用方法

```python
from common.L4_1_models.iit_integration import get_iit_integration

iit = get_iit_integration(entity_dim=128, time_steps=50, tau=15.0)
phi = iit.phi_computer.compute_phi_geometric(state_matrix_np)   # 单次 Φ 计算
# 或完整意识矩阵
from common.L3_0_base.models_cognitive.iit_integration import CognitiveMatrixIIT
cm = CognitiveMatrixIIT(n_nodes=32)
cm.update_from_agent_state({"energy": 0.8, "curiosity": 0.5, "attention": 0.7})
level = cm.get_consciousness_level()   # 意识水平分级
```

## 2.4 验证状态
- **P45-R7 修复**：工厂 `get_iit_integration` 原无参调用 `MIPSearcher(pc=phi)` → TypeError（缺 pc 参数），已修复；
- 验证通过（40/40）；Φ 计算为 numpy 确定性实现，GNN 估计器有 load 持久化。

## 2.5 与全脑架构的关系
- IIT 提供**意识水平度量**（Φ 轨迹），接入意识验证基线（P68）与 WBCCM 意识迭代；
- `_system_mount.yaml` 通过工厂方法装配，L8 失败不影响系统启动。
