# P348-P0B MTP 损失接线执行专项文档

> 日期：2026-09-20
> 状态：✅ 已完成并验证（探针 exit 0，架构审查 0 WARNING）
> 类型：零风险接线（已实现 → 接通）
> 上位文档：[P348 全球开发视角算法与公开参考项目对接大方向专项文档](P348_全球开发视角算法与公开参考项目对接大方向专项文档.md)
> 对应短板：#2 MTP loss 占位

---

## 一、背景与目标

### 1.1 为什么要做这项

P348 §三 短板 #2「MTP loss 占位」的实锤是：多 Token 预测（MTP）头的
**结构已实现**（`StandardMTPHead`，含四头变体），但**它的损失从未被接线**——
`MTPLossStrategyMixin._compute_mtp_loss()` 原为纯占位恒 `return None`，
且 `AutoregressiveModel.enable_mtp()` **零调用方**：
头部权重不进任何计算图，属「有实现无学习」。

P348 §四 给出的借鉴口径是 DeepSeek-V3 / HRM-Text 的 MTP 设计——
**学其多步预测的 loss 与 mask 组织方式，独立实现**（规则 F：不搬代码）。

本项要做的不是新算法，而是把**已存在的 MTP 头接到统一训练图上**，
使其真正产生梯度（L8 零回归：未启用时行为与接线前完全一致）。

### 1.2 本项范围与红线

- **只做接线，不做算法**：不新写预测头、不新写训练器、不新建模块（P145）。
- **配置式声明优先**（P340）：开关走 YAML（`unified_engine.mtp`），不改代码即可关断。
- **不硬编码配置路径**（P327）：头按模块名导入、目标态来自 e2e 前向导出，无路径硬编码。
- **零回归**（架构原则 L8）：`enabled=false`（缺省）→ 权重 0 → `_compute_mtp_loss` 返回
  `None`，逐位等价于接线前；任何失败一律降级不阻塞主训练。
- **移一个，验一个**：探针验证通过后即删探针，不留验证碎片。

---

## 二、改动清单（接线点）

| # | 文件 | 改动 | 作用 |
|:-:|------|------|------|
| 1 | `src/common/L4_0_engines/training/strategies/mtp_loss_strategy.py` | 重写 `_compute_mtp_loss`（真实现）；新增 `_ensure_mtp_head` / `_resolve_mtp_vocab` | 消费端：读 e2e 导出隐藏态 → 建头 → 交叉熵 → 真实 MTP 损失 |
| 2 | `src/common/L4_0_engines/training/whole_brain/training_engine.py` | `__init__` 增 `_mtp_num_heads`；`load_config()` 读 `unified_engine.mtp` 并调 `set_mtp_config()` | 配置驱动：让 YAML 声明生效，`set_mtp_config` 首次获得调用方 |
| 3 | `src/common/L4_0_engines/training/strategies/param_discovery_mixin.py` | `_discover_e2e_param_sources` 增 MTP 头参数收集 | 头参数纳入统一优化器（防白算） |
| 4 | `src/common/L4_0_engines/training/strategies/unified_optimizer_mixin.py` | `_sync_lazy_optimizer_params` 增 MTP 头检测 | 懒创建晚于优化器 → 下一步检测缺失并重建（防白算） |
| 5 | `src/common/L4_0_engines/training/strategies/unified_step_strategy.py` | `run_unified_step` 增 MTP 损失并入 | 生产训练循环接线（原无 MTP 调用） |
| 6 | `src/common/L4_0_engines/cognitive/loss_mixin.py` | `compute_e2e_loss` 成功路径末尾导出 `_last_mtp_hidden` / `_last_mtp_target_ids` | 生产者端：复用本次前向、保留计算图 |
| 7 | `src/common/L4_0_engines/cognitive/e2e_language_bridge.py` | `__init__` 初始化 `_last_mtp_hidden` / `_last_mtp_target_ids = None` | 导出字段初值（无前向时安全读取） |
| 8 | `configs/services/training/unified_training.yaml` | 新增 `unified_engine.mtp: {enabled, loss_weight, num_draft_tokens, num_heads}` | 配置式开关（P340），缺省 `enabled=false` 零回归 |

### 2.1 关键设计点

- **五环链路**（图：生产者 → 配置 → 消费 → 注册 → 调用）：
  ① 生产者：`E2ELanguageBridge.compute_e2e_loss` 成功路径把本次前向的
    `sem_vec`（隐藏态，保留图）与 `target_token_ids` 存到 bridge 实例；
  ② 配置：`training_engine.load_config()` 读 `unified_engine.mtp`；
  ③ 消费：`_compute_mtp_loss()` 经 `E2ELanguageBridge.get_instance()` 取
    `_last_mtp_*`，首访懒建头 `StandardMTPHead` 并与右移目标算交叉熵；
  ④ 注册：头参数在 `_discover_e2e_param_sources` + `_sync_lazy_optimizer_params` 登记；
  ⑤ 调用：`train_step` 与 `run_unified_step` **两条循环**均已挂接。
- **懒创建而非启动即建**：头需按隐藏态维度 `d_model` 构造，而该维度在首次前向才可知，
  故 `_ensure_mtp_head(hidden)` 首次调用时构造并缓存于 `self._mtp_head`；
  其参数由 `_sync_lazy_optimizer_params` 下一步检测缺失并重建优化器——这是
  「懒创建组件」的标准接线法（与 UCMA 同源）。
- **d_model / vocab 与 e2e 同源**：`d_model = hidden.size(-1)`；
  `vocab_size` 取自 `core.concept_decoder.vocab_size`，缺失时回落
  `get_vocab_capacity()`（本次探针解析为 **2048**），保证 MTP 头与语言头词表一致。
- **右移目标组织**：`future = target_ids[:, 1:1+k]`；序列不足补 0 且
  `cross_entropy(..., ignore_index=0)`，并加「全 pad → 返回 `None`」守卫，杜绝 NaN。
- **契约不变**：`_mtp_loss_weight <= 0`（缺省）时函数第一行即 `return None`，
  调用方 `e2e_loss + weight * None` 分支不执行 → 与原占位行为完全一致。

---

## 三、验证（探针，已按「验后即删」清理）

探针 `_probe_p0b_mtp.py`（临时，验证后已删除）覆盖 5 组检查：

| 检查项 | 结果 |
|--------|------|
| ① 零回归守卫：权重 0 → `None` | ✅ `weight=0.0 -> None` |
| ② 词表解析（`concept_decoder` 缺失 → `get_vocab_capacity` 回退） | ✅ `_resolve_mtp_vocab() = 2048` |
| ③ 正常路径：非 `None` + 头创建 + 梯度回传 | ✅ `loss is None? False`；`head: StandardMTPHead | k=2 | heads=4 | lm_head.vocab=2048`；`head 参数有梯度: 20｜非零梯度: 20` |
| ④ 形状/数据守卫（3D hidden / 目标 len<2 / 全 pad / hidden=None） | ✅ 四条全部退化为 `None`，不抛异常 |
| ⑤ 异常路径（词表 0 → 头构造失败） | ✅ `vocab=0 -> None`（降级不启用，不阻塞） |

- MTP 损失统计：`{'steps': 1, 'mtp_loss_sum': 7.5956…, 'enabled': True, 'last': 7.5956…}`。
- 探针最终 `exit 0`（`PROBE_P0B_OK`）。
- **关键结论**：`StandardMTPHead` 全部 **20 个参数均获得非零梯度**——
  MTP 头**不再白算**，短板 #2 的「有实现无学习」已被接通。
- 架构审查：`python scripts/architecture_audit.py` → **CRITICAL 0 / WARNING 0**
  （INFO 1898 均为既有代码长度项），满足 P348 §六.6「无新增 WARNING」。

---

## 四、连带修复的缺陷

本项严格只接一根线（MTP loss），**未连带发现独立潜伏缺陷**；
`_compute_mtp_loss` / `_ensure_mtp_head` / `_resolve_mtp_vocab` 三处均为**新增实现**，
所有失败分支按 L8 一并落地（非事后补丁）：

| 序 | 失败分支 | 降级行为 |
|:-:|----------|----------|
| 1 | `_mtp_loss_weight <= 0` | 返回 `None`（零回归） |
| 2 | bridge 未导出隐藏态/目标（`None`） | 返回 `None` |
| 3 | hidden/target 非张量、维度非 2、目标序列 <2 | 返回 `None` |
| 4 | 头构造失败（`d_model`/`vocab` ≤ 0、导入异常） | 返回 `None` 并告警 |
| 5 | 目标全 pad（交叉熵无有效位） | 返回 `None`（杜绝 NaN） |
| 6 | 优化器同步/发现异常 | 静默跳过（`except` + 注释 `L8`） |

---

## 五、本轮发现但**未修复**（超出 P0-② 范围，单列待办）

依「移一个，验一个 / 不要一次性全改（原则四）」，以下为证据已固化、
**留待独立立项**的发现，本项**未改动**：

### F2（中）概念解码 mixin 硬编码配置路径（P327，承接 P0-A 未决项）

- 证据：`matrix_concept_decoder_mixin.py:73` 硬编码
  `configs/unified_training.yaml`，无 `config_router.get_config_path` 回落；
  该路径在本轮配置重构后**已失效**（真实文件在
  `configs/services/training/unified_training.yaml`），属 P327 + 路径陈旧双重问题。
- 建议：按同文件 L147-154 的兄弟写法统一走路由（独立小项）。

### F6（中，本轮新增）训练引擎内残留硬编码配置路径（P327）

- 证据：`training_engine.py` 的 `init_train_infer_loop`（约 L580-594）以
  6× `os.path.dirname` 拼接硬编码 `configs/train_infer_loop.yaml`，
  且包裹在 `try/except Exception: pass` 中，失败静默。
- 影响：配置重构后该路径同样脆弱；因在 `try/except` 内，表现为「静默不加载」。
- 建议：单独立项改走 `config_router.get_config_path`（P327），**不在本接线项内扩面**。

### F7（低，本轮新增）`AutoregressiveModel.enable_mtp()` 仍零调用方

- 证据：`autoregressive.py` 的 `enable_mtp()` 仍无任何调用方。
- 判读：本项走的是**训练侧** MTP 损失接线；`enable_mtp` 属**推理侧**推测解码开关，
  两者目标不同但共享 `StandardMTPHead`。是否统一切换由推理侧立项决定，
  **不属本训练接线范围**。

---

## 六、治理合规核对

| 约束 | 落实 |
|------|------|
| 不新建独立模块/训练器/验证脚本（P145） | ✅ 只改既有文件；探针为临时脚本，验后即删 |
| 不硬编码配置路径（P327） | ✅ 头按模块名导入；开关走 YAML；无新增硬编码路径 |
| 配置式声明优先（P340） | ✅ `mtp` 声明在 `unified_engine`，缺省关断 |
| 基类统一 / 单向依赖 | ✅ 头参数经既有 `_discover_e2e_param_sources` 登记，无新增反向依赖 |
| 零回归降级（L8） | ✅ `enabled=false` → 权重 0 → 返回 `None`，逐位等价接线前 |
| 禁止复制第三方可执行代码（规则 F） | ✅ 仅借鉴 DeepSeek-V3/HRM-Text 的 loss 组织思想，独立实现于既有头 |
| 每行 ≤ 100 字符 | ✅ |
| 架构审查无新增 WARNING | ✅ CRITICAL 0 / WARNING 0 |
| 文档幽灵链接自检 | ✅ 本项**无新增**幽灵链接（全文仅用相对路径交叉引用）；⚠️ 全库自检当前 `exit 1`，为 221 处**既有**待修复项（非本项引入，详见 P348-P0A §五 F5） |

---

## 七、变更记录

| 日期 | 版本 | 变更 | 作者 |
|------|------|------|------|
| 2026-09-20 | v1.0.0 | 首版：完成 MTP 损失接线（生产者导出 → 配置读取 → 懒建头交叉熵 → 优化器注册 → 双循环调用）；探针验证 20 参数全获非零梯度（`exit 0`），架构审查 0 WARNING；新增 F6/F7 两项待办 | 天道系统架构组 |
