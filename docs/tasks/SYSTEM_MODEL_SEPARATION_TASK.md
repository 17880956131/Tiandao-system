# P2-D：系统-模型分离专项方案

> **文档版本**：v1.0  
> **创建日期**：2026-07-16  
> **优先级**：P2（工程完善阶段）  
> **关联文档**：TASK_ROADMAP_REMAINING.md §四、WHOLE_BRAIN §8-§11

---

## 一、问题陈述

### 1.1 现状

当前架构已从概念上定义了 **模型层（L4）与系统层（L5）** 的分离，`WHOLE_BRAIN` §8 明确提出了两层架构。但实际代码中存在两处模糊问题：

**问题 1**：C4 系统（`consciousness_loop`、`desktop_loop`、`distributed_loop`）通过 13 个桥接模块间接操作模型，但缺乏统一的调用规范。

**问题 2**：Bootstrap 过程中模型与系统混合初始化，没有明确的"先模型、后系统"装配顺序。

**问题 3**：`BaseBusinessSystem` 类定义了 `register_component` 机制，但各组件的调用接口不统一。

### 1.2 目标

实现 **Model-System Bridge 桥接器**，明确模型层（不依赖系统）与系统层（通过桥接器访问模型）的边界。

## 二、任务拆解

### 2.1 `P2-D1`：实现 Model-System Bridge 桥接器 — 难度: 中，工作量: 1.5d

**产物**：`src/common/L4_0_engines/bridge/model_system_bridge.py`

**设计**：

```python
class ModelSystemBridge:
    """
    模型-系统桥接器：为 C4 系统提供唯一且规范的模型访问入口。

    职责边界：
      - 模型层 (L4)：负责前向推理、训练、权重管理，不依赖任何系统
      - 系统层 (L5)：负责调度编排、环境感知、业务逻辑，通过桥接器调用模型
    """

    def __init__(self):
        self._model = None  # SelfAssemblingModel
        self._orchestrator = None  # SelfEvolvingOrchestrator

    # ──── 推理接口 ────
    def infer(self, text, sensory_context=None, audio_context=None):
        """统一推理入口"""
        return self._model.lm_forward(
            text, sensory_context, audio_context, return_hidden=True
        )

    def get_consciousness_state(self):
        """获取当前意识状态"""
        return self._orchestrator.H.born_probabilities()

    # ──── 训练接口 ────
    def train_step(self, text):
        """执行一步训练（由系统层触发，如 desktop_loop）"""
        return self._orchestrator.train_step(text)

    # ──── 状态查询 ────
    def get_brain_regions_activity(self):
        """获取各脑区当前激活状态"""
        ...

    def get_memory_snapshot(self, top_k=10):
        """获取工作记忆当前内容"""
        ...

    # ──── 生命周期 ────
    def bind(self, orchestrator):
        """Bootstrap 完成后绑定 orchestrator"""
        self._orchestrator = orchestrator
        self._model = orchestrator.model

    def unbind(self):
        """系统关闭时解绑"""
        self._orchestrator = None
        self._model = None
```

**单例模式**：通过 `get_model_system_bridge()` 全局访问。

**验收**：
- 通过 `ModelSystemBridge` 调用推理，输出与直接调用 `model.lm_forward()` 一致
- 系统层不直接 `import` 模型层模块（只 import bridge）

### 2.2 `P2-D2`：明确 C4 系统职责边界 — 难度: 低，工作量: 0.5d

**产物**：在现有系统代码中添加 `@system_boundary` 装饰器

**每个 C4 系统需要明确三类信息**：

| 系统 | 调用方向 | 数据流 | 是否依赖模型 |
|------|---------|--------|:-----------:|
| `consciousness_loop` | 意识循环 | 希尔伯特状态 → 认知矩阵 → 意识输出 | ✅ |
| `desktop_loop` | 桌面监控 | 虚拟屏 → 画面分析 → 动作决策 | ✅ |
| `distributed_loop` | 分布式同步 | 知识图谱 → 跨节点同步 → 一致性检查 | ✗（仅KG） |
| 天网 (tianwang) | 安全感知 | 网络流量 → 威胁检测 → 告警 | ✗（规则引擎） |
| 天眼 (tianyan) | 视觉监控 | 摄像头流 → 目标检测 → 事件 | ✅（视觉模型） |
| 天盾 (tiandun) | 安全防护 | DDoS检测 → 防火墙规则 → 封禁 | ✗（iptables） |
| 天牢 (tianlao) | 隔离沙箱 | 可疑文件 → 沙箱执行 → 行为分析 | ✗（虚拟机） |
| 天劫 (tianjie) | 主动攻击 | 漏洞检测 → 渗透测试 → 报告 | ✗（Metasploit） |
| 天机 (tianji) | 决策推理 | 上下文 → 逻辑推理 → 决策输出 | ✅ |
| 天书 (tianshu) | 知识管理 | 知识图谱读写 → 推理查询 | ✗（SQLite+KG） |
| 天工 (tiangong) | 工具调用 | CLI命令 → 执行 → 结果解析 | ✗（subprocess） |

**操作**：在 5 个依赖模型的系统入口加 `bridge = get_model_system_bridge()` 调用。
**其余 6 个不依赖模型的系统加 `@system_boundary(uses_model=False)` 注释。**

**验收**：每个 C4 系统的 `__init__.py` 顶部有清晰的职责声明注释

### 2.3 `P2-D3`：推动 C4 系统通过桥接器调用 — 难度: 低，工作量: 0.5d

**操作**：
1. 替换 `systems/tianji/__init__.py` 中的直接模型调用
2. 替换 `consciousness_loop` 中对 `self.H` 的直接引用
3. 替换 `desktop_loop` 中对 `self.model` 的直接引用
4. 更新 `BaseBusinessSystem` 基类增加 `self.bridge` 属性

**改动范围**（仅 3-5 处，影响面小）：
- `src/systems/tianji/__init__.py`
- `src/common/L5_2_services/c4/consciousness/loop.py`
- `src/common/L5_2_services/c4/desktop/loop.py`
- `src/systems/tiandao/base.py` — BaseBusinessSystem 基类

**验收**：搜索 `from.*model import` 在 `systems/` 和 `c4/` 下为 0

### 2.4 `P2-D4`：验证系统层不直接操作模型 — 难度: 低，工作量: 0.3d

**产物**：`tests/test_system_model_separation.py`

**测试**：
```python
def test_systems_dont_import_model():
    """系统层不直接导入模型层模块"""
    forbidden = ['L4_0_engines.modeling', 'L4_1_models', 'self.assembling.model']
    for sys_file in glob('src/systems/**/*.py') + glob('src/common/L5_2_services/c4/**/*.py'):
        content = read(sys_file)
        for pattern in forbidden:
            assert pattern not in content, f"{sys_file} 直接引用了模型层: {pattern}"

def test_bridge_is_singleton():
    """桥接器是单例"""
    b1 = get_model_system_bridge()
    b2 = get_model_system_bridge()
    assert b1 is b2
```

**验收**：`pytest tests/test_system_model_separation.py -v` 全部通过

---

## 三、依赖关系

```
P2-D1（实现 ModelSystemBridge）
    ↓
P2-D2（标注系统边界）← 可并行
P2-D3（替换直接调用）← 依赖 P2-D1
    ↓
P2-D4（验证测试）← 依赖 P2-D1 + P2-D3
```

**前置依赖**：P1-B5 已完成（端到端训练验证），确保桥接器能正确使用训练接口。

## 四、风险

| 风险 | 概率 | 缓解 |
|------|:----:|------|
| 桥接器导致推理延迟增加 | 低 | 桥接器只是薄壳转发，无额外开销 |
| C4 系统有隐式模型依赖 | 中 | D4 测试会自动发现 |
| consciousness_loop 高频调用（2Hz） | 中 | 桥接器内部使用锁 + 缓存状态快照 |

## 五、交付物

| 文件 | 类型 |
|------|:----:|
| `src/common/L4_0_engines/bridge/model_system_bridge.py` | 新增核心模块 |
| `tests/test_system_model_separation.py` | 验证测试 |
| 更新 4 个 C4 系统文件 | 重构 |

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*ModelSystemBridge单例+BaseBusinessSystem.bridge+C4边界注解, 11/11测试通过*
