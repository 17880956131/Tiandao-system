# P379 - 运行时设备 Fallback 机制专项

> **日期**：2026-09-23
> **问题**：组件在 XPU 上训练失败时，没有自动切 CPU 的机制
> **方案**：两层硬件自适应——设备选择 fallback + 运行时失败 fallback

---

## 一、问题背景

### 发现的问题

| 现象 | 原因 |
|------|------|
| 组件在 XPU 上训练报错 | XPU 驱动/兼容性问题 |
| 组件单独测正常，系统里出错 | 系统层面调用链有问题 |
| 硬件自适应机制没起作用 | 只有选设备时的 fallback，没有运行时的 fallback |

### 根因分析

| 层 | 有没有 fallback | 说明 |
|----|----------------|------|
| **选设备阶段** | ✅ 有 | DeviceRoleResolver 试 XPU→失败→试 CPU |
| **运行阶段** | ❌ 没有 | 模型已经移到 XPU 了，训练时出错，不会自动切回 CPU |

**问题**：设备选择时 fallback 只决定"用哪个设备"，一旦选定了 XPU，后面训练出错了就不管了。

---

## 二、解决方案

### 两层硬件自适应机制

```
第一层：选设备时
  DeviceRoleResolver
    试 XPU → 成功 → 用 XPU
    试 XPU → 失败 → 试 CPU → 用 CPU

第二层：运行时训练失败时
  组件在 XPU 上跑 train_step
    成功 → 继续训练
    失败 → 自动切 CPU 重试
      成功 → 继续训练
      失败 → 报错
```

### 代码实现

**位置**：`src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py`

```python
except Exception as e:
    _logger.error("[P145] 组件训练失败 %s: %s", component_name, e)
    # [P379] 运行时设备 fallback
    try:
        _comp_dev = get_module_device(component)
        if _comp_dev is not None and 'cpu' not in str(_comp_dev):
            _logger.warning("[P379] 组件 %s 在 %s 上失败，自动切 CPU 重试", ...)
            component.to('cpu')
            batch_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v ...}
            result = component.train_step(batch_cpu, global_step)
            _logger.info("[P379] 组件 %s CPU fallback 成功!", component_name)
    except Exception as e2:
        _logger.error("[P379] 组件 %s CPU fallback 也失败: %s", ...)
```

---

## 三、修复的 Bug

### Bug：torch 局部变量作用域问题

**现象**：所有组件在 XPU 上都报 `local variable 'torch' referenced before assignment`

**根因**：在 except 块里写了 `import torch`，Python 作用域规则导致整个函数认为 torch 是局部变量，前面用到 torch 的地方就报错。

**修复**：把 `import torch` 从 except 块里去掉，用全局的 torch。

---

## 四、验证结果

### Fallback 生效的组件

| 组件 | XPU 结果 | CPU 重试 | 状态 |
|------|---------|---------|------|
| vision_encoder | ❌ 失败 | ✅ 成功 | fallback 生效 |
| audio_encoder | ❌ 失败 | ✅ 成功 | fallback 生效 |
| generative_vision_encoder | ❌ 失败 | ✅ 成功 | fallback 生效 |
| spiking_cnn | ❌ 失败 | ✅ 成功 | fallback 生效 |

### 最终训练结果

| 指标 | 数值 |
|------|------|
| 训练成功 | 2/2 步 ✅ |
| 训练组件数 | 32个 ✅ |
| total_loss | 71.88 |

---

## 五、为什么需要这个机制？

### 硬件现状

- Intel Arc 130T GPU (XPU, 16GB)
- XPU 驱动还不完善，很多组件跑不了
- CPU 稳定但慢

### 没有 fallback 的问题

| 问题 | 后果 |
|------|------|
| 一个组件在 XPU 上失败 | 整个训练都停了 |
| 不知道是硬件问题还是代码问题 | 调试困难 |
| 每次都要手动改配置 | 麻烦 |

### 有了 fallback 之后

| 好处 | 说明 |
|------|------|
| 自动降级 | XPU 跑不了就自动用 CPU |
| 不影响其他组件 | 一个组件 fallback 了，其他组件继续跑 |
| 自动发现硬件问题 | 日志里能看到哪些组件 XPU 跑不了 |

---

## 六、硬件自适应两层机制总结

| 层 | 时机 | 机制 | 代码位置 |
|----|------|------|---------|
| 第一层 | 选设备时 | DeviceRoleResolver | `src/common/L2_0_tools/hardware/device_role.py` |
| 第二层 | 训练失败时 | 运行时 fallback | `whole_brain_component_mixin.py` except 块 |

---

## 七、一句话总结

**加了两层硬件自适应：第一层选设备时试 XPU→失败→试 CPU；第二层训练时在 XPU 上出错→自动切 CPU 重试。这样 XPU 上跑不了的组件自动降级到 CPU，不影响整个训练流程。**
