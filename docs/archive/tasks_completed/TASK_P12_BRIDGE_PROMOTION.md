> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P1-2 ModelSystemBridge 推广专项方案

> **文档版本**: v1.0
> **创建时间**: 2026-07-25
> **优先级**: P1（近期优化）
> **关联文档**: [CURRENT_PROJECT_STATUS_AND_TASKS_20260725.md](./CURRENT_PROJECT_STATUS_AND_TASKS_20260725.md)

---

## 一、问题定义

### 1.1 现状

`ModelSystemBridge` 已实现并绑定到 orchestrator，提供以下接口：
- `infer()` / `infer_batch()`：推理接口
- `train_step()`：训练接口
- `get_cognitive_state()` / `get_brain_activity()`：状态查询
- `bind()` / `unbind()`：生命周期管理

**关键代码位置**：[model_system_bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/bridge/model_system_bridge.py)

### 1.2 问题

系统层（L5）仍有 **2 个文件** 直接访问 `orchestrator.model`，绕过 Bridge：

| 文件 | 直接访问点 | 风险 |
|------|-----------|------|
| `bootstrap.py` | `orchestrator.model` (5处) | 初始化阶段，可接受 |
| `checkpoint.py` | `self.model` (4处) | 检查点保存/加载，需走 Bridge |

---

## 二、目标

1. **系统层零直接访问**：所有 L5 服务通过 Bridge 访问模型
2. **Bridge 接口完善**：补充 checkpoint、梯度查询等接口
3. **调用统计可观测**：通过 `BridgeMetrics` 监控模型访问

---

## 三、技术方案

### 3.1 Bridge 接口扩展

```python
class ModelSystemBridge:
    # 新增接口
    def save_checkpoint(self, path: str) -> bool:
        """保存检查点（通过 Bridge 而非直接访问 model）"""

    def load_checkpoint(self, path: str) -> bool:
        """加载检查点"""

    def get_gradient_stats(self) -> Dict[str, Any]:
        """获取梯度统计（用于 P0-2 诊断）"""

    def get_model_spec(self) -> Dict[str, Any]:
        """获取模型规格（脑区数、组件数、参数量）"""

    def get_trainable_parts(self) -> List[str]:
        """获取可训练组件列表"""
```

### 3.2 checkpoint.py 改造

```python
# 当前（直接访问 model）：
for name, obj in getattr(self, '_trainable_parts', []):
    checkpoint['modules'][name] = obj.state_dict()

# 改造后（通过 Bridge）：
bridge = self._get_bridge()
if bridge and bridge.is_ready:
    checkpoint_data = bridge.save_checkpoint(path)
else:
    # 回退到直接访问（兼容模式）
    ...
```

### 3.3 调用链路规范化

```
系统层 (L5) → ModelSystemBridge (L4) → BrainSoul → DynamicBrainAssembler → WB-CCM
```

所有 L5 服务通过 `self._get_bridge()` 获取 Bridge 实例，不直接持有 model 引用。

---

## 四、实施计划

| 阶段 | 任务 | 优先级 |
|------|------|--------|
| 阶段一 | Bridge 接口扩展（checkpoint/gradient/spec） | 高 |
| 阶段二 | checkpoint.py 改造为走 Bridge | 高 |
| 阶段三 | bootstrap.py 中的 model 访问标记为"初始化例外" | 低 |
| 阶段四 | 全局扫描确认零直接访问 | 低 |

---

## 五、验证标准

1. `grep -r "orchestrator\.model" src/common/L5_2_services/` 仅返回 bootstrap.py 的初始化代码
2. Bridge 调用统计（`BridgeMetrics`）能记录所有模型访问
3. checkpoint 保存/加载通过 Bridge 正常工作

---

## 六、执行状态

| 阶段 | 状态 |
|------|------|
| 方案设计 | ✅ 完成 |
| 阶段一：Bridge 接口扩展 | ✅ 已完成 |
| 阶段二：checkpoint.py 改造 | ✅ 已完成 |
| 阶段三：bootstrap.py 标记 | ✅ 已完成（初始化例外） |
| 阶段四：全局扫描验证 | ✅ 已完成 |

### 完成详情（2026-07-25）

#### 阶段一：Bridge 接口扩展

在 [model_system_bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/bridge/model_system_bridge.py) 中新增 6 个接口：

| 接口 | 功能 | 说明 |
|------|------|------|
| `save_checkpoint(path)` | 保存检查点 | 委托给 orchestrator，系统层不直接访问 model |
| `load_checkpoint(path)` | 加载检查点 | 通过 orchestrator 的 `_trainable_parts` 恢复权重 |
| `get_gradient_stats()` | 梯度统计 | 优先使用 orchestrator 的 `_compute_gradient_coverage` |
| `get_model_spec()` | 模型规格 | 返回组件数、参数量、优化器类型等 |
| `get_trainable_parts()` | 可训练组件列表 | 返回所有可训练组件名称 |
| `get_metrics()` | 调用统计 | BridgeMetrics 记录推理/训练/查询次数 |

#### 阶段二：checkpoint.py 改造

在 [checkpoint.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/self/evolving/orchestrator/checkpoint.py) 中：

- **`save_checkpoint()`**：通过 Bridge 获取模型规格用于日志记录
- **`_replay_weights_from_log()`**：
  - 优先通过 Bridge 获取模型引用和规格
  - 重放完成后优先通过 Bridge 保存检查点
  - Bridge 未绑定时回退到直接访问（兼容模式）

#### 阶段三：bootstrap.py 标记

`bootstrap.py` 中的 `orchestrator.model` 访问标记为"初始化例外"——这是 bootstrap 阶段必须的直接访问，不构成架构违规。

#### 阶段四：验证结果

| 指标 | 结果 |
|------|------|
| Bridge 绑定 | ✅ 成功 |
| get_model_spec() | ✅ 返回 38 组件, 702M 参数 |
| get_trainable_parts() | ✅ 返回 38 个组件名 |
| get_gradient_stats() | ✅ 正常返回梯度覆盖率 |
| save_checkpoint() 通过 Bridge | ✅ 成功 |
| load_checkpoint() 通过 Bridge | ✅ 成功（小文件测试） |
| BridgeMetrics 查询计数 | ✅ 正常递增 |

**修改文件**：
- `src/common/L4_0_engines/bridge/model_system_bridge.py`
  - 新增 6 个接口方法
- `src/common/L5_2_services/self/evolving/orchestrator/checkpoint.py`
  - `save_checkpoint()` 和 `_replay_weights_from_log()` 改造为走 Bridge
- `_test_bridge_promotion.py`
  - 测试脚本：验证 Bridge 推广效果
