# P601 CPU 训练 / GPU 推理分工专项（P510/P599 双熔断 + 推理 XPU 保持）

> **状态**：已完成
> **侧别**：混合侧
> **类型**：任务记录

> 背景链：P598（推理模型 XPU 归位）→ 本专项（2026-10-11 用户明确决策：**CPU 训练 + GPU 推理**——XPU 训练历史 0xc06d007f 崩溃面隔离，推理走 GPU 无崩溃史）
> 复现：真机验证闭环（PID 30756，2026-10-11），见"三、验证结果"
> 数据产物：`configs/systems/adaptive_device.yaml`（cpu_ops 追加 training）、`logs/tiandao.log`（PID 30756）

## 一、用户决策与分工目标

用户指令："**那就做好分工，由 CPU 来训练，由 GPU 来推理**"。

| 侧 | 设备 | 依据 |
|----|------|------|
| 训练 | **CPU** | XPU 训练历史 0xc06d007f 驱动硬崩（P510 降级史）；CPU 训练稳定 |
| 推理 | **GPU（XPU）** | 推理无崩溃史（P526/P598 真机实证）；Arc 130T 16GB 可用 |

## 二、实现机制（配置驱动 + 一处代码对齐，全部可回滚）

### 1. 配置层：`configs/systems/adaptive_device.yaml`

`cpu_ops: [assembly, dequant, warmup] → [assembly, dequant, warmup, training]`

- `training` 进入 cpu_ops → **P510 熔断生效**：`WholeBrainTrainingEngine.__init__` 检测到 `cpu_ops 含 training` → `self._device = "cpu"`（训练引擎强制 CPU）
- `inference` **不在** cpu_ops → 推理熔断（chat_helpers）不触发，内部推理保持本地 XPU
- 覆写 P502-v7（2026-10-07 解封训练）决策——本轮按用户明确指令改回，P510 崩溃反馈兜底保留

### 2. 代码层：`UnifiedTrainingBridge.device` property 补 P599 熔断

`src/common/L4_0_engines/training/unified_bridge/__init__.py`：
- device property 读 `adaptive_device.yaml` cpu_ops，含 `training` 且探测设备非 cpu → **强制返回 cpu**
- 对齐 WholeBrainTrainingEngine 的 P510（训练桥接→统一训练编排器 device=cpu → 编排器 `to(cpu)` 统一迁移训练组件）
- 配置缺失 → 保持原设备（L8 优雅降级，零回归）

**分工边界**：推理侧不动——`apply_to_torch`（P598 修复）继续把 core（SelfAssemblingModel，含 DeepSeek 注入权重）迁移 XPU；`inference` 段角色（generate_decoder/semantic_encode）保持 `preferred:[xpu,cuda]`。

## 三、验证结果（2026-10-11 真机，PID 30756）

| 项 | 结果 | 日志证据 |
|----|------|----------|
| 训练引擎设备 | **CPU** | `[P510] 崩溃面隔离：训练强制 CPU（cpu_ops 含 training，原设备=xpu）` |
| 训练执行 | 10 步完成（CPU） | `Phase4a 训练步 0: loss=19677.4857` / `全脑训练完成: 10步, 耗时=0.2s` |
| 推理 core 迁移 | **XPU（保持）** | `brain_soul: torch迁移 applied=True model_moved=True (torch 默认 device 已切到 xpu)` |
| 推理主干设备 | xpu | `tiandao.trunk: 配置加载完成: 4 分支, 主干=SelfAssemblingModel, 认知=3, 设备=xpu` |
| GPU 引擎活动 | 4-5%（推理侧） | `\GPU Engine(*)\Utilization Percentage` 实测 |
| CPU 占用 | **11%** | `Win32_PerfFormattedData_PerfOS_Processor` 实测 |
| 崩溃 | 无 | 无 0xc06d007f/CRITICAL/Traceback |

**分工生效链**（可复核）：`cpu_ops 含 training` → WholeBrainTrainingEngine `[P510] 强制 CPU` → Phase4a 训练在 CPU 完成；推理 core 由 `apply_to_torch`（P598）保持 XPU → GPU 引擎有活动。

## 四、诚实边界

1. `unified_training_bridge: 训练设备已设为 xpu`（06:50:02）来自 `detect_hardware()` 模块函数（探测结果），**非训练实际设备**——本次运行训练入口为 WholeBrainTrainingEngine（P510 已强制 CPU）；UnifiedTrainingBridge 编排器懒加载未被触发，P599 熔断为**防御性生效**（编排器一旦创建即走 cpu）。若后续训练路径切到 bridge 编排器，P599 自动接管。
2. 训练编排器 `to(cpu)` 会把注册组件迁 CPU 训练；推理路径组件（core）由 `_skip` 逻辑跳过二次迁移，保持 XPU。
3. 全脑组件（22 脑区）device_role_registry 仍声明 `preferred:[xpu,cuda]`——训练时由训练引擎/编排器统一迁 CPU（引擎设备优先），推理时保持角色分配。未改 registry（避免扩大改动面）；若真机训练出现设备不匹配，下一步调整 `whole_brain` 段训练组件为 `preferred:cpu`。
4. 改动未提交 git（与 P593/P594/P598 一致，统一待提交）。

## 五、回滚方式

```powershell
# 配置回滚：cpu_ops 移除 training（P510/P599 熔断失效，训练回 XPU）
# 代码回滚：反向 Edit UnifiedTrainingBridge.device property，或 git 恢复
git checkout -- src/common/L4_0_engines/training/unified_bridge/__init__.py
```
