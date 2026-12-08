# P348-P0A 视觉 VAE 解码器接线执行专项文档

> 日期：2026-09-20
> 状态：✅ 已完成并验证（探针 exit 0，架构审查 0 WARNING）
> 类型：零风险接线（已实现 → 接通）
> 上位文档：[P348 全球开发视角算法与公开参考项目对接大方向专项文档](P348_全球开发视角算法与公开参考项目对接大方向专项文档.md)
> 对应短板：#3 视觉生成全缺；前置审计：[P334](P334_视觉世界模型框架现状审计与生成能力补全专项文档.md)

---

## 一、背景与目标

### 1.1 为什么要做这项

P348 §三 短板 #3「视觉生成全缺」的实锤是：视觉编码器（能看）与
JEPA 世界模型（能在 latent 空间预测）都已就位，但**缺少把 latent 还原为像素的
解码环节**——世界模型预测出的状态无法变成可见画面，图像/视频产出为零。

P334 §五 阶段 1 给出的权威验收口径只有三步：
「实现简化版视觉解码器 → 单元测试（随机 latent→图片）→ **集成到世界模型网关**」。
前两步组件侧已完成，缺的是**第三步：真正接进网关让调用方能拿到图**。

### 1.2 本项范围与红线

- **只做接线，不做算法**：不新写解码器、不新写训练器、不新建模块（P145）。
- **配置式声明优先**（P340）：开关走 YAML，不改代码即可关断。
- **不硬编码配置路径**（P327）：解码器按注册名从 `ComponentRegistry` 解析。
- **零回归**（架构原则 L8）：任何失败一律降级，不改 `predicted_screen` 既有契约。
- **移一个，验一个**：探针验证通过后即删探针，不留验证碎片。

---

## 二、改动清单（接线点）

| # | 文件 | 改动 | 作用 |
|:-:|------|------|------|
| 1 | `src/common/L4_0_engines/cognitive/world_model_gateway.py` | `_on_init` 解析 `pixel_decode`；新增 `_get_vision_decoder` / `_decoder_in_dim` / `_decoder_device` / `_decode_predicted_pixels`；改写 `imagine()`；`get_activation_report()` 增 `pixel_decode` 段 | 网关 `imagine()` 在状态级 `predicted_screen` 之外附加像素级 `predicted_image` |
| 2 | `src/common/L2_0_tools/connectors/bootstrap_adapter.py` | `_factory_vision_generative_model` 内新增 `model.register_as_trainable_component()`（try/except） | 让唯一生产创建点把解码器注册进组件表，使网关可按名解析 |
| 3 | `configs/model/world_model/world_model_gateway.yaml` | 新增 `pixel_decode: {enabled: true, component_name: vision_generative_model}` | 配置式开关（P340），关断即回退零回归 |
| 4 | `src/common/L4_0_engines/cognitive/cognitive_loop_backend.py` | 网关 `imagine()` 消费由 `r.get(...)` 改为 `getattr(...)`（兼容 dict） | 修消费契约：网关返回 `SimpleNamespace` 而非 dict，原 `.get` 必抛异常致真实预测被丢弃 |
| 5 | `src/common/L4_1_models/matrix/matrix_concept_decoder_mixin.py` | 补 `import os` / `_vocab_capacity()` / `import torch.nn.functional as F` | 修 P168 提取丢导入（见 §四） |
| 6 | `src/common/L4_1_models/matrix/matrix_consciousness_mixin.py` | 补 `import os` | 同上 |

### 2.1 关键设计点

- **按注册名解析而非硬编码路径**：`_get_vision_decoder()` 走
  `ComponentRegistry.get_instance().get(self._pixel_decode_component)`，
  组件名来自 YAML，符合 P327 / P340。
- **`_decoder_device()` 的必要性**：`VisionGenerativeModel` **不是 `nn.Module`**，
  而是承载多个 `nn.Module` 子模块的普通混入容器，**没有 `parameters()`**。
  故设备必须通过遍历 `dir(decoder)` 找首个 `nn.Module` 子模块的参数设备来推断，
  失败则回落 CPU——这是本轮探针暴露的真实缺陷（详见 §四）。
- **契约不变**：`predicted_screen` 维度/类型不变；`predicted_image` 为新增
  可选字段，仅在解码成功时出现。

---

## 三、验证（探针，已按「验后即删」清理）

探针 `tmp/p0a_probe_vision_decode.py`（临时，验证后已删除）覆盖 6 项检查：

| 检查项 | 结果 |
|--------|------|
| 解码器注册 + 网关按名解析 | ✅ 注册返回 True，解析命中 |
| 网关配置生效 | ✅ `enabled=True component=vision_generative_model` |
| `predicted_image` 形状/取值范围/来源 | ✅ `shape=(3,64,64)`，范围 `[0.139, 0.836]`⊂`[0,1]`，`image_source=vision_generative_model.imagine_frame` |
| `predicted_screen` 契约不变 | ✅ `shape=(8,)` 保持 |
| 激活报告 | ✅ `pixel_decode={'enabled': True, 'decoder': '已解析', 'stats': {'attempt':1,'hit':1,'miss':0}}` |
| 降级路径（`enabled=False`） | ✅ 不再产出 `predicted_image`，零回归 |

- 探针最终 `exit 0`（`PROBE_OK`）。
- 残留日志为**既有良性项**：`加载预训练权重失败: header too large`、
  ONNX LSTM batch 维度提示——均为未训练权重/无关通道，非本项引入。
- 架构审查：`python scripts/architecture_audit.py` → **CRITICAL 0 / WARNING 0**
  （INFO 1898 均为既有代码长度项），满足 P348 §六.6「无新增 WARNING」。

---

## 四、连带修复的缺陷（探针逐层暴露）

本项严格只接一根线，但探针在端到端路径上逐层暴露出 5 个**既有潜伏缺陷**，
其中 4 个直接阻断链路，故随本项一并修复：

| 序 | 缺陷 | 根因 | 修复 |
|:-:|------|------|------|
| 1 | `AttributeError: 'VisionGenerativeModel' object has no attribute 'parameters'` | 该模型非 `nn.Module`，`next(dec.parameters())` 取设备必炸 | 新增 `_decoder_device()` 遍历 `dir()` 推断设备 |
| 2 | `NameError: name 'os' is not defined`（概念解码 mixin L35） | P168 长文件拆分时模块级 `import os` 未随方法迁移 | 补 `import os` |
| 3 | `NameError: name '_vocab_capacity' is not defined`（L66） | `_vocab_capacity()` 未随方法迁移 | 补模块级 `_vocab_capacity()`，与 `matrix/core.py` 同源委托 `vocab_config`，不复制逻辑 |
| 4 | `NameError: name 'F' is not defined`（知识底座初始化降级） | `import torch.nn.functional as F` 丢失 | 补 `import torch.nn.functional as F` |
| 5 | `NameError: name 'os' is not defined`（意识 mixin L207+） | 同上 P168 丢失 | 补 `import os` |

> **共性根因（重要）**：上述 2–5 属同一类——**P168 混入提取时丢失了模块级导入/辅助函数**，
> 且被宽泛 `except` 吞掉，长期以「静默降级」伪装成正常。修完后
> `CognitiveMatrixCore` 初始化由「直接死掉」变为「仅剩非致命降级」。

---

## 五、本轮发现但**未修复**（超出 P0-① 范围，单列待办）

依「移一个，验一个 / 不要一次性全改（原则四）」，以下为**证据已固化、
留待独立立项**的发现，本项**未改动**：

### F1（高）世界模型网关矩阵路径为死路径

- 证据：`world_model_gateway.py` 的 `_try_get_matrix()` 检查
  `hasattr(CognitiveMatrixCore, "imagine_next_state")`，但全项目
  `imagine_next_state` **只定义在** `matrix/variants/multimodal.py` 的
  `LightweightImageGenerator` 上，`CognitiveMatrixCore` 从不具备该方法。
- 后果：配置 `matrix_priority: true`（`world_model_gateway.yaml:11`）却
  `self._matrix` 恒为 `None`，`predict_next` 的矩阵分支永不命中，恒回退
  pixel/JEPA/KAN/规则后端。
- 建议：单独立项决定「矩阵侧世界模型的规范化归属」（是让
  `CognitiveMatrixCore` 暴露统一 `imagine_next_state`，还是改由经注册的
  组件承担），**不宜在本接线项内草率改**。

### F2（中）概念解码 mixin 硬编码配置路径（P327）

- 证据：`matrix_concept_decoder_mixin.py:73` 硬编码
  `configs/unified_training.yaml`，无 `config_router.get_config_path` 回落；
  同文件 L147-154 的兄弟路径已是合规写法。
- 建议：按兄弟写法统一走路由（独立小项）。

### F3（中）P168 提取丢导入的**面**尚未审计完

- 本轮只修了「探针走到」的 2 个 mixin；同类丢失可能存在于其他被拆分文件，
  当前无系统化扫描。
- 建议：单独立项做一次「混入提取后模块级符号可用性」静态扫描，**不在此项内扩面**。

### F4（低）像素世界模型后端未启用

- `world_model_gateway.yaml` 无 `pixel_world_backend` 段，
  `PixelWorldModelBackend`（P325）保持 OFF。属**有意保持**，另项决定是否启用。

### F5（中）全库文档幽灵链接 221 处待修复

- 证据：`python scripts/check_ghost_doc_links.py` →
  `total=3182 幽灵引用=372（白名单=151 / 待修复=221）`，`exit 1`。
  现存待修复项集中在 `configs/*.yaml` 中嵌入的 `file:///` 文档链接（指向已归档/更名的
  `docs/design`、`docs/tasks`、`docs/archive` 等），**均为既有存量，非本项引入**
  （本项全文仅用相对路径交叉引用）。
- 影响：P348 §六.6「`check_ghost_doc_links.py` 必须 exit 0」当前处于**未满足**状态。
- 建议：单独立项做一次「配置内嵌文档链接 → 相对路径/去链接」批量治理，**不在本接线项内扩面**。

---

## 六、治理合规核对

| 约束 | 落实 |
|------|------|
| 不新建独立模块/训练器/验证脚本（P145） | ✅ 只改既有文件；探针为临时脚本，验后即删 |
| 不硬编码配置路径（P327） | ✅ 解码器按注册名解析；开关走 YAML |
| 配置式声明优先（P340） | ✅ `pixel_decode` 声明在 YAML |
| 基类统一 / 单向依赖 | ✅ 仅经 `ComponentRegistry` 公开接口解析，无新增反向依赖 |
| 零回归降级（L8） | ✅ 全部失败路径返回 `None`，`predicted_screen` 契约不变 |
| 每行 ≤ 100 字符 | ✅ |
| 架构审查无新增 WARNING | ✅ CRITICAL 0 / WARNING 0 |
| 文档幽灵链接自检 | ✅ 本项**无新增**幽灵链接（全文仅用相对路径交叉引用，未引入 `file:///` 链接）；⚠️ 全库自检当前 `exit 1`，为 221 处**既有**待修复项（非本项引入，另见 §五 F5） |

---

## 七、变更记录

| 日期 | 版本 | 变更 | 作者 |
|------|------|------|------|
| 2026-09-20 | v1.0.0 | 首版：完成视觉 VAE 解码器接线（网关 `imagine()` → `predicted_image`），含注册点、配置声明、消费契约修复与 4 项 P168 连带缺陷修复；探针验证通过并清理 | 天道系统架构组 |
| 2026-09-20 | v1.0.1 | 回流登记：入索引并在 P348 §七.5 勾销；修正 §六 幽灵链接结论为「本项无新增」，新增 F5（全库 221 处既有待修复） | 天道系统架构组 |
