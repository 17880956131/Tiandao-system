# 小脑 CMAC 控制器模块专项文档

> 状态：🟢 已文档化（模块本身已实现并通过 P45 算法验证）
> 日期：2026-08-11（文档补齐，对账表 🟡→🟢）
> 代码位置：`src/common/L4_1_models/cerebellum/cmac.py`
> 基类：`common.L3_0_base.base.cerebellum.controller.BaseCerebellumController`
> 关联：P45 未验证算法验证与断链修复专项方案

## 一、设计原理

**CMAC（Cerebellar Model Articulation Controller，Albus 1975）**——模拟小脑皮层的时序误差在线修正模型，用于运动控制中的"预测-校正"闭环。

生物对应与算法映射：

| 生物结构 | CMAC 算法 | 代码实现 |
|---|---|---|
| 颗粒细胞分块 | 输入→哈希→权重索引 | `_hash_state` + `_hash_to_indices` |
| 并行纤维加权求和 | 多块权重平均 | `self._cmac_weights[idx_tensor].mean(dim=0)` |
| 攀爬纤维教学信号 | 预测误差→LMS 更新 | `_learn` / `train_step` 反向传播 |
| 浦肯野细胞输出 | 修正后的信号 | 门控融合输出 |

**双通路融合设计**（核心创新）：
1. **神经网络通路**：`input_encoder → hidden_layer → output_head`（可微 MLP 编码）；
2. **CMAC 通路**：状态哈希 → 权重查表 → 加权求和（局部泛化、快速修正）；
3. **门控融合**：`output = gate * nn_output + (1-gate) * cmac_output`，`gate = sigmoid(mean(h))`——神经网络主导全局、CMAC 主导局部时序修正。

**权重表**：`_cmac_weights` 为 `nn.Parameter(weight_count, output_dim)`，可随全脑训练反向传播（非固定表）。

## 二、代码结构

| 成员 | 说明 |
|---|---|
| `CerebellumCMACController.__init__` | 参数：`input_dim/output_dim`（默认 64）、`learning_rate`（0.01）、`tile_count`（32 分块）、`weight_count`（256 权重）；层配置可注入 `layer_config` |
| `forward(x)` | 可微前向：双通路 + 门控融合；支持 1D/2D 输入 |
| `train_step(state, target, optimizer)` | 完整训练步：MSE + CMAC 权重 L2 正则 → backward → step；返回 `{loss, predicted, cmac_weight_norm}` |
| `_forward(state_np)` | 纯 CMAC 预测（numpy 接口，推理用） |
| `_correct(target, predicted)` | 误差修正（攀爬纤维信号，置信度加权部分修正） |
| `_learn(state, target, actual)` | 在线 LMS 更新（兼容接口，主路径为 train_step 反传） |
| `predict_inverse(target, current_state)` | **逆向映射**：给定期望输出 → 随机扰动搜索最优输入（动作规划：想动到 X → 需要发什么命令） |

## 三、使用方法

```python
from common.L4_1_models.cerebellum.cmac import CerebellumCMACController
import torch

# 1. 实例化（小脑 64 维状态 → 64 维运动命令）
cerebellum = CerebellumCMACController(input_dim=64, output_dim=64,
                                      learning_rate=0.01, tile_count=32)

# 2. 训练（时序误差在线修正）
state = torch.randn(64)       # 当前感觉运动状态
target = torch.randn(64)      # 期望运动输出
result = cerebellum.train_step(state, target)   # {loss, predicted, cmac_weight_norm}

# 3. 推理预测
out = cerebellum(state)       # 门控融合输出 (64,)

# 4. 逆向规划（动作意图 → 运动命令）
desired = target.numpy()
cmd = cerebellum.predict_inverse(desired, state.numpy())
```

## 四、验证状态（P45）

- R-系列算法验证通过（40/40），确认 CMAC 权重表可训练、门控融合前向可用；
- 权重初始化 `xavier_uniform_`、防发散 clip（`w_norm > 5.0` 缩放）。

## 五、与全脑架构的关系

- 小脑区（运动时序误差修正）在 `L5_0_core` 运动链路中提供"预测-校正"；
- `_cmac_weights` 参与全脑含参组件训练覆盖（P53 冷启动训练链路）；
- 无外部依赖，纯 torch/numpy，L8 降级安全（任何异常走 BaseCerebellumController 兜底）。
