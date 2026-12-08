# 天道系统 — 路径健康检查专项规范

> 版本: v1.0
> 日期: 2026-07-13
> 状态: 强制执行
> 适用范围: 系统启动、模块初始化、CI/CD、开发调试

---

## 一、为什么需要路径健康检查？

### 1.1 历史教训

本项目因路径问题已导致 **多次隐性故障**：

| 日期 | 问题 | 影响 | 发现方式 |
|------|------|------|---------|
| 2026-07-13 | `config_get` 读错文件名（system_config.yaml → system.yaml） | 全局配置失效 | 专项诊断 |
| 2026-07-13 | `ConfigIntegrator` 缺少 PROJECT_ROOT 导入 | 配置驱动初始化全断 | 专项诊断 |
| 2026-07-13 | `path_canon` 项目根算错一层（parents[3] → parents[4]） | 路径规范化体系全错 | 专项诊断 |
| 2026-07-13 | `LocalModelReasoner` 硬编码错误 key | 主模型权重加载失败 | 专项诊断 |
| 2026-07-13 | `system.yaml` 转义字符致 YAML 解析失败 | 配置静默失效 | 调试中偶然发现 |
| 2026-07-13 | `self_assembling_model` 权重搜索路径不匹配 | 主模型找不到权重 | 专项诊断 |

**共同特征**：
- 都是"静默失败"——不报错，只返回空/默认值
- 问题发生后系统还能"带病运行"，只是功能降级
- 很难从表象判断根因是路径问题

### 1.2 设计原则

| 原则 | 说明 |
|------|------|
| **启动必检** | 系统启动第一件事就是跑路径检查，不通过直接报错退出 |
| **单一权威** | 所有路径从 `path_constants.PROJECT_ROOT` 出发，禁止 `parents[N]` 硬编码 |
| **失败要响** | 路径/配置错误必须报错，禁止静默返回空值 |
| **分层检查** | L1 核心路径 → L2 配置文件 → L3 权重数据 → L4 可选数据 |
| **可追溯** | 每次检查输出报告，记录到日志 |

---

## 二、路径健康检查分级

### L1 核心路径（必检，失败即退出）

| 检查项 | 路径 | 检查内容 |
|--------|------|---------|
| 项目根目录 | `PROJECT_ROOT` | 存在、可读取、包含 `src/` 和 `configs/` |
| 配置目录 | `configs/` | 存在、可读 |
| 源码目录 | `src/` | 存在、可读 |
| 数据根目录 | `data/` | 存在、可读 |

### L2 配置文件（必检，失败即退出）

| 检查项 | 文件 | 检查内容 |
|--------|------|---------|
| 系统配置 | `configs/system.yaml` | 存在、YAML 可解析、关键节点非空 |
| 推理配置 | `configs/model/reasoner.yaml` | 存在、YAML 可解析、backend 有效 |
| 权重注册 | `configs/common/weights/weight_registry.yaml` | 存在、YAML 可解析、models 非空 |
| 路径注册 | `configs/common/path/path_registry.yaml` | 存在、YAML 可解析 |
| 模块集成 | `configs/systems/integration/module_integration.yaml` | 存在、YAML 可解析 |

### L3 核心权重数据（必检，失败告警可降级）

| 检查项 | 路径 | 检查内容 |
|--------|------|---------|
| 权重根目录 | `data/weights/` | 存在 |
| 主模型权重 | self_assembling_model | 在 WeightRegistry 中可找到 |
| 检查点目录 | `data/checkpoints/` | 存在、至少有 1 个 .pt 文件 |
| 词表 | `data/vocab/unified_vocab.json` | 存在、可读取 |
| 嵌入矩阵 | `data/embeddings/emb_pretrained.npy` | 存在 |

### L4 可选数据（仅信息展示，不影响启动）

| 检查项 | 路径 |
|--------|------|
| 知识库 | `data/knowledge/knowledge_graph.json` |
| 记忆系统 | `data/memory/trunk_memories.json` |
| 自演化训练 | `data/self_evolving/training_log.jsonl` |
| 记忆归档 | `data/memory_archive/` |
| 连续性快照 | `data/continuity/snapshots/` |
| 视觉感知权重 | `data/weights/modal_vision/` |
| 黄金基线 | `data/golden_baselines/` |

---

## 三、检查模块实现规范

### 3.1 模块位置

```
src/common/L2_0_tools/path/path_health_check.py
```

属于 L2 工具层，在 L1 配置/路径常量可用后立即加载。

### 3.2 API 设计

```python
class PathHealthChecker:
    """路径健康检查器"""

    def check_all(self, level: str = "L3") -> HealthReport:
        """执行全量检查，level 控制检查深度"""

    def check_L1_core(self) -> List[CheckResult]:
        """L1 核心路径检查"""

    def check_L2_configs(self) -> List[CheckResult]:
        """L2 配置文件检查"""

    def check_L3_weights(self) -> List[CheckResult]:
        """L3 权重数据检查"""

    def check_L4_optional(self) -> List[CheckResult]:
        """L4 可选数据检查"""

    def assert_L1_L2(self) -> None:
        """断言 L1+L2 全部通过，失败抛出 PathHealthError"""

@dataclass
class CheckResult:
    name: str           # 检查项名称
    level: str          # L1 / L2 / L3 / L4
    passed: bool        # 是否通过
    path: str           # 检查的路径
    message: str        # 详细信息
    severity: str       # critical / warning / info

@dataclass
class HealthReport:
    results: List[CheckResult]
    total: int
    passed: int
    failed: int
    warnings: int
    duration_ms: float

    def summary(self) -> str: ...
    def failed_items(self) -> List[CheckResult]: ...
```

### 3.3 集成位置

路径检查必须在以下位置被调用：

1. **SystemOrchestrator.start()** — 第 0 阶段之前
2. **reasoner_factory.get_reasoner()** — 首次调用时
3. **WeightRegistry.load()** — 加载注册配置后
4. **main.py / 入口脚本** — 导入后第一时间

---

## 四、反模式：禁止这样写路径

### ❌ 禁止 1：用 `parents[N]` 硬编码项目根

```python
# 错误 — 目录结构一改就错
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
```

```python
# 正确 — 从 path_constants 导入
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
```

### ❌ 禁止 2：配置解析失败静默返回空

```python
# 错误 — 问题被隐藏
try:
    return yaml.safe_load(open(path))
except Exception:
    return {}
```

```python
# 正确 — 至少打 error 日志
try:
    return yaml.safe_load(open(path))
except Exception as e:
    logger.error("配置文件解析失败: %s, error: %s", path, e)
    raise  # 或返回默认值但明确标记
```

### ❌ 禁止 3：相对路径字符串拼接

```python
# 错误 — 平台不一致、路径分隔符问题
cfg_path = "configs/" + "system.yaml"
```

```python
# 正确 — 用 pathlib
cfg_path = PROJECT_ROOT / "configs" / "system.yaml"
```

### ❌ 禁止 4：硬编码模型 key / 文件名

```python
# 错误 — 配置改了代码不知道
wr.has_weights('self.assembling.model')
```

```python
# 正确 — 从配置读取
model_key = cfg.get("model_key", "self_assembling_model")
wr.has_weights(model_key)
```

---

## 五、标准检查命令

### 5.1 快速检查（L1+L2）

```bash
python -m common.L2_0_tools.path.path_health_check --level L2
```

### 5.2 完整检查（L1+L2+L3+L4）

```bash
python -m common.L2_0_tools.path.path_health_check --level L4
```

### 5.3 只检查特定类别

```bash
python -m common.L2_0_tools.path.path_health_check --category configs
python -m common.L2_0_tools.path.path_health_check --category weights
```

### 5.4 输出 JSON 报告

```bash
python -m common.L2_0_tools.path.path_health_check --json report.json
```

---

## 六、CI/CD 集成建议

在 CI 流水线中加入：

```yaml
steps:
  - name: 路径健康检查
    run: python -m common.L2_0_tools.path.path_health_check --level L3
    # 失败即终止后续步骤
```

---

## 七、历史路径问题根因汇总

### 为什么路径问题在这个项目里特别多？

```
顶层设计：配置驱动 + 统一路径注册表
    ↓ 漏了一层
实现层：多个路径系统各自计算项目根（4 套）
    ↓ 漏了一层
代码层：大量硬编码路径字符串
    ↓ 保护层
异常层：try/except 静默吞错，永远返回默认值
    ↓ 表现为
用户感知："为什么改了配置不生效？" "为什么路径不对？"
```

### 五大根因

1. **多权威源**：`path_constants` / `path_canon` / `ConfigIntegrator` / 各模块内部 各算各的项目根
2. **金字塔架构**：L1-L5 分层导致文件深度不一，`parents[N]` 硬编码容易数错
3. **目录重构频繁**：v1→v7.2 多次结构迭代，路径常量最容易被遗漏
4. **异常静默吞错**：`get_system_config()` 任何错误都返回空字典，问题被隐藏
5. **理念与实现脱节**：设计上"配置驱动"，但代码里大量硬编码路径字符串

### 治本方向

- 统一到单一权威路径源（`path_constants.PROJECT_ROOT`）
- 启动时强制路径健康检查（本规范）
- 配置解析失败必须报错（不静默）
- 代码审查 checklist 增加"路径检查项"

---

## 八、检查清单（Code Review 用）

新增/修改路径相关代码时，对照检查：

- [ ] 是否从 `path_constants.PROJECT_ROOT` 出发构造路径？
- [ ] 是否使用 `pathlib.Path` 而非字符串拼接？
- [ ] 配置解析失败时是否有明确报错？
- [ ] 模型 key / 文件路径是否从配置读取而非硬编码？
- [ ] 新路径是否加入了路径健康检查的检查项？
- [ ] Windows 路径中的反斜杠是否做了正确处理（用单引号/原始字符串）？
- [ ] 跨平台测试了吗？（Windows / Linux / macOS）

---

*文档版本: v1.0 | 创建日期: 2026-07-13 | 维护者: Tiandao System*
