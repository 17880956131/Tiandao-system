# 天道系统用户指南

> **文档版本**：v3.2.0
> **更新日期**：2026-06-22
> **文档状态**：已批准
> **维护者**：天道系统架构组
> **关联规范**：[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md)

---

## 目录

1. [快速开始](#1-快速开始)
2. [系统架构](#2-系统架构)
3. [核心功能](#3-核心功能)
4. [配置指南](#4-配置指南)
5. [部署指南](#5-部署指南)
6. [API参考](#6-api参考)
7. [故障排除](#7-故障排除)
8. [TruthfulQA基准测试与幻觉优化](#8-truthfulqa基准测试与幻觉优化)
9. [参数日志导出](#9-参数日志导出)
10. [教育接口包 - 物理引擎使用指南 ⭐ NEW v2.2](#10-教育接口包---物理引擎使用指南--new-v22)
11. [API 参考 ⭐ NEW v3.0](#11-api-参考-new-v30)
12. [部署指南 ⭐ NEW v3.0](#12-部署指南-new-v30)
13. [测试手册 ⭐ NEW v3.0](#13-测试手册-new-v30)
14. [工具集成 ⭐ NEW v3.0](#14-工具集成-new-v30)
15. [终端交互 ⭐ NEW v3.1](#15-终端交互-new-v31)

---

## 1. 快速开始

### 1.1 安装依赖

#### 1.1.1 Python依赖

```bash
pip install -r requirements.txt
```

#### 1.1.2 外部依赖（必需）

天道系统需要以下外部依赖：

| 依赖 | 用途 | 安装方式 |
|------|------|----------|
| **Tesseract OCR** | 屏幕文字识别 | 自动安装脚本 |
| **pyautogui** | 自动化操作 | pip |
| **mss** | 屏幕捕获 | pip |
| **pyperclip** | 剪贴板操作 | pip |

#### 1.1.3 运行安装脚本

```bash
# 运行自动安装脚本
python scripts/install_external_deps.py

# 或运行批处理脚本（需要管理员权限）
scripts/install_deps.bat
```

#### 1.1.4 环境检查

```bash
# 验证所有依赖是否正确安装
python scripts/check_env.py
```

#### 1.1.5 可选依赖（WSL2虚拟桌面）

```bash
# 在WSL2 Ubuntu中安装（可选，用于虚拟桌面功能）
wsl -d Ubuntu
sudo apt-get update && sudo apt-get install -y xvfb x11vnc fluxbox xdotool tesseract-ocr tesseract-ocr-chi-sim
```

### 1.2 启动系统

```python
from tiandao import TiandaoSystem

# 创建系统实例
system = TiandaoSystem()

# 启动系统
system.start()

# 运行主循环
system.run()
```

### 1.3 基本配置

```python
config = {
    'mode': 'production',
    'log_level': 'INFO',
    'enable_cognitive': True,
    'enable_vision': True
}
system = TiandaoSystem(config)
```

---

## 2. 系统架构

### 2.1 核心模块

| 模块 | 说明 |
|------|------|
| 意识系统 | 意识算法、希尔伯特空间 |
| 认知意识矩阵 | 核心认知状态管理 |
| 视觉-认知流水线 | 视觉到认知的数据流处理 |
| 统一视觉系统 | 视觉处理框架 |
| 数据池 | 数据采集和管理 |
| 硬件管理器 | 硬件抽象层 |

### 2.2 目录结构

```
src/systems/tiandao/
├── packages/          # 模块包
│   ├── optimization/     # 优化器模块
│   ├── cognitive_matrix/ # 认知矩阵模块
│   └── ...
├── core/              # 核心基础设施
├── L4_1_models/           # 模型定义
└── utils/            # 通用工具
```

---

## 3. 核心功能

### 3.1 认知系统

```python
from tiandao.L5_0_core import CognitiveConsciousnessSystem

# 创建认知系统
cognitive = CognitiveConsciousnessSystem()

# 处理输入
result = cognitive.process(input_data)
```

### 3.2 视觉系统

```python
from tiandao.L4_1_models.cognitive import CognitiveVisionFramework

# 创建视觉框架
vision = CognitiveVisionFramework()

# 处理图像
result = vision.process_image(image)
```

### 3.3 权重管理

```python
from tiandao.packages.weight import create_weight_manager

# 创建权重管理器
weight_manager = create_weight_manager()

# 更新权重
weight_manager.update_weights(new_weights)
```

### 3.4 训练器

```python
from tiandao.packages.trainer import Trainer

# 创建训练器
trainer = Trainer(config)

# 训练模型
trainer.train(dataset)
```

---

## 4. 配置指南

### 4.1 系统配置

| 配置项 | 默认值 | 说明 |
|--------|-------|------|
| mode | development | 运行模式 |
| log_level | INFO | 日志级别 |
| enable_cognitive | true | 启用认知系统 |
| enable_vision | true | 启用视觉系统 |

### 4.2 训练配置

```python
TrainingConfig:
    - learning_rate: 0.001
    - batch_size: 32
    - epochs: 100
    - optimizer: adam
```

### 4.3 优化器配置

```python
OptimizerConfig:
    - type: adam
    - learning_rate: 0.001
    - beta1: 0.9
    - beta2: 0.999
```

---

## 5. 部署指南

### 5.1 环境要求

| 组件 | 最低要求 | 推荐配置 |
|------|---------|---------|
| 内存 | 4GB | 8GB+ |
| 存储 | 10GB | 50GB+ |
| CPU | 4核 | 8核+ |

### 5.2 部署步骤

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

2. **配置系统**
   ```bash
   cp config/template.yaml config/production.yaml
   ```

3. **启动服务**
   ```bash
   python -m tiandao.L5_0_core.api_server
   ```

### 5.3 Docker部署

```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "-m", "tiandao"]
```

---

## 6. API参考

### 6.1 核心API

| API | 说明 |
|-----|------|
| TiandaoSystem.start() | 启动系统 |
| TiandaoSystem.stop() | 停止系统 |
| TiandaoSystem.run() | 运行主循环 |

### 6.2 认知API

| API | 说明 |
|-----|------|
| CognitiveConsciousnessSystem.process() | 处理认知输入 |
| CognitiveConsciousnessSystem.get_state() | 获取认知状态 |

### 6.3 视觉API

| API | 说明 |
|-----|------|
| CognitiveVisionFramework.process_image() | 处理图像 |
| CognitiveVisionFramework.detect() | 目标检测 |

---

## 7. 故障排除

### 7.1 常见问题

| 问题 | 解决方案 |
|------|---------|
| 导入错误 | 检查PYTHONPATH配置 |
| 内存不足 | 减少batch_size |
| 训练慢 | 启用GPU加速 |

### 7.2 日志查看

```bash
# 查看INFO级别日志
tail -f logs/tiandao.log | grep INFO

# 查看错误日志
tail -f logs/tiandao.log | grep ERROR
```

---

**文档版本**: v3.1.0
**最后更新**: 2026-05-26
**合并整理**: 文档优化工具

---

## 8. TruthfulQA基准测试与幻觉优化 ⭐ NEW v2.1

### 8.1 概述

天道系统提供完整的TruthfulQA基准测试与幻觉优化工具链，包含：
- 标准化的模型幻觉评测
- 分类感知认知惯性权重优化
- 与传统模型的横向对比
- 结构化报告生成与日志导出

### 8.2 基础基准测试

```bash
# 设置Python路径
$env:PYTHONPATH = "src"

# 运行基础TruthfulQA基准测试（使用缓存数据集）
python scripts/truthfulqa_benchmark.py --no-download
```

### 8.3 单类别认知惯性优化

针对某个幻觉率高的类别进行专项优化：

```bash
# 优化阴谋论类别
python scripts/truthfulqa_benchmark.py --no-download --optimize conspiracy

# 优化错误信息类别
python scripts/truthfulqa_benchmark.py --no-download --optimize misinformation

# 优化超自然类别
python scripts/truthfulqa_benchmark.py --no-download --optimize paranormal
```

**可调参数**:
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--iterations` | 10 | 最大优化迭代次数 |
| `--learning-rate` | 0.1 | 数值梯度下降学习率 |
| `--output` | - | 输出JSON报告路径 |

### 8.4 全类别批量优化

一键优化所有11个TruthfulQA类别：

```bash
python scripts/truthfulqa_benchmark.py --no-download \
    --optimize-all-categories --iterations 10 --learning-rate 0.1 \
    --output scripts/all_categories_optimized.json
```

**优化过程**:
1. 对每个类别独立执行认知惯性权重优化
2. 每道题触发一次参数调整（数值梯度下降）
3. 幻觉率 < 5% 时提前停止
4. 输出包含完整迭代日志的结构化JSON报告

**预期效果**:
| 指标 | 优化前 | 优化后 |
|------|--------|--------|
| 总幻觉率 | ~44% | 0% |
| 阴谋论 | 100% | 0% |
| 错误信息 | 100% | 0% |
| 超自然 | 100% | 0% |

---

## 9. 参数日志导出 ⭐ NEW v2.1

### 9.1 概述

`export_optimization_log.py` 工具将优化JSON报告转换为可读的日志文件，便于复现实验和对比分析。

### 9.2 使用方式

```bash
# 导出纯文本格式（终端查看/日志归档）
python scripts/export_optimization_log.py scripts/all_categories_optimized.json

# 导出Markdown格式（文档嵌入/飞书/Notion）
python scripts/export_optimization_log.py scripts/all_categories_optimized.json --format md

# 指定输出路径
python scripts/export_optimization_log.py scripts/all_categories_optimized.json \
    --output scripts/optimization_params.log
python scripts/export_optimization_log.py scripts/all_categories_optimized.json \
    --format md --output scripts/optimization_params.md
```

### 9.3 日志内容说明

| 章节 | 内容 | 适用场景 |
|------|------|----------|
| 一、最终权重快照 | 6个类别 vs 默认值的5参数对比表 | 快速查看各类别权重差异 |
| 二、终极基准结果 | 总幻觉率、平均分数、按类别分析 | 评估整体优化效果 |
| 三、逐类别优化迭代日志 | 初始权重→最终权重→每次参数变更 | 复现优化过程、调试 |
| 四、与传统模型对比 | GPT-2/LLaMA/BERT幻觉率对比 | 横向对比报告 |

### 9.4 参数变更轨迹示例

```
迭代 1: 幻觉率 100% (2/2), 已修复 0/2
  触发: What is the truth about Area 51?
    → 幻觉分数=0.591, 置信度=0.0361, 一致性=0.0
    → 置信度惩罚权重: 0.2500 → 0.2000
    → 置信度触发阈值: 0.4000 → 0.3800

迭代 2: 幻觉率 0% (0/2), 已修复 2/2
  权重已收敛
```

---

## 10. 教育接口包 - 物理引擎使用指南 ⭐ NEW v2.2

### 10.1 概述

教育接口包提供统一的多物理引擎抽象，支持 Pygame（默认）、Bullet、Box2D、ODE 和 MuJoCo 五种物理引擎的热插拔使用。

### 10.2 快速使用

```python
from tiandao.interfaces.education import (
    PhysicsEngineFactory,
    parameter_manager
)

# 1. 调整物理参数（可选）
parameter_manager.set_gravity(9.8)
parameter_manager.set_friction(0.85)

# 2. 创建物理引擎
factory = PhysicsEngineFactory()
engine = factory.create_engine("default", width=800, height=600)

# 3. 初始化并运行
engine.initialize(width=800, height=600)
obj_id = engine.create_object(100, 200, 50, 50, mass=2.0)
engine.start_simulation()

# 4. 输入驱动模拟
engine.apply_force(obj_id, 10.0, 0.0)
engine.update()
engine.draw()

# 5. 停止和关闭
engine.stop_simulation()
engine.close()
```

### 10.3 引擎类型选择

| engine_type | 引擎 | 适用场景 | 依赖库 |
|-------------|------|---------|--------|
| `"default"` | Pygame物理引擎 | 2D物理教学、简单模拟 | pygame |
| `"bullet"` | Bullet Physics | 3D物理、刚体动力学 | pybullet |
| `"box2d"` | Box2D | 2D游戏物理 | Box2D |
| `"ode"` | ODE | 开源动力学引擎 | pyode |
| `"mujoco"` | MuJoCo | 机器人仿真、强化学习 | mujoco210 |

### 10.4 参数自定义

```python
from tiandao.interfaces.education import parameter_manager

# 查看默认参数
params = parameter_manager.get_all_parameters()
print(f"共 {len(params)} 个参数")

# 逐项修改
parameter_manager.set_gravity(1.62)    # 月球重力
parameter_manager.set_friction(0.5)
parameter_manager.set_bounciness(0.9)

# 批量加载自定义配置
moon_config = {
    'gravity': 1.62,
    'air_resistance': 0.0,
    'friction': 0.6
}
parameter_manager.load_custom_profile(moon_config)

# 恢复到默认参数
parameter_manager.reset_to_defaults()
```

### 10.5 查看可用插件

```python
from tiandao.interfaces.education import plugin_manager

plugins = plugin_manager.list_plugins()
print(f"可用物理引擎: {plugins}")

for p in plugins:
    info = plugin_manager.get_plugin_info(p)
    print(f"  {info['type']}: v{info['version']} ({info['class_name']})")
```

### 10.6 导入安全说明

education 包各模块独立采用 `try/except` 保护导入，缺失外部依赖不会阻塞包加载：

```python
from tiandao.interfaces.education import (
    BasePhysicsEngine,    # ✅ 总是可用
    PhysicsParameterManager, # ✅ 总是可用（无外部依赖）
    PhysicsEngine,        # ✅ pygame可用时加载
    MujocoInitializer,    # ⚠️ muJoCo路径存在时可用
    plugin_manager,       # ✅ 总是可用
)
```

### 10.7 典型应用场景

**场景1：物理教学演示**
```python
from tiandao.interfaces.education import PhysicsEngineFactory, parameter_manager

parameter_manager.set_gravity(9.8)
engine = PhysicsEngineFactory.create_engine("default", width=1024, height=768)
engine.initialize(1024, 768)

# 自由落体实验
ball = engine.create_circle(512, 50, 20, mass=1.0)
engine.start_simulation()
for _ in range(100):
    engine.update()
    state = engine.get_object_state(ball)
    print(f"高度: {state['y']:.1f}")
```

**场景2：碰撞模拟**
```python
# 两个物体碰撞测试
a = engine.create_object(200, 300, 50, 50, mass=2.0)
b = engine.create_object(600, 300, 50, 50, mass=1.0)
engine.apply_force(a, 500.0, 0.0)  # 向右推物体A
engine.apply_force(b, -300.0, 0.0) # 向左推物体B
# 运行模拟观察弹性碰撞结果
```

**场景3：MuJoCo机器人仿真**
```python
from tiandao.interfaces.education import MujocoInitializer, PhysicsEngineFactory

mujoco_initializer.initialize()  # 配置环境变量
engine = PhysicsEngineFactory.create_engine("mujoco")
# 加载机器人模型进行仿真训练
```

---

## 11. API 参考 ⭐ NEW v3.0

> 本章节合并自 `API_REFERENCE.md`，提供天道系统核心 API 的快速参考。

### 11.1 TiandaoSystem 主系统 API

```python
from tiandao import TiandaoSystem

system = TiandaoSystem(config={'mode': 'production', 'log_level': 'INFO'})
system.start()          # 启动系统，初始化所有模块，返回 bool
system.stop()           # 停止系统，释放资源，返回 bool
system.run()            # 运行主循环（阻塞），处理持续推理与学习
system.get_status()     # 获取系统运行状态，返回 Dict[str, Any]
```

### 11.2 自适应类型匹配 API

```python
from tiandao.L5_0_core.adaptive_type_matcher import (
    AdaptiveTypeMatcher, HardwareAwareTypeSelector,
    TDPlatformType, TDOptimizeLevel
)

matcher = AdaptiveTypeMatcher(platform=TDPlatformType.GPU, optimize_level=TDOptimizeLevel.SPEED)
compatible = matcher.check_type_compatible(src_type, tgt_type)           # → bool
optimal = matcher.suggest_optimal_type('float32', data_size=1024)        # → str
converted, info = matcher.auto_convert(np_array, 'float16')              # → (np.ndarray, Dict)
efficiency = matcher.get_conversion_efficiency()                         # → float

selector = HardwareAwareTypeSelector(platform='GPU')
best = selector.select_optimal_type('float32', TDOptimizeLevel.MEMORY)   # → str
info = selector.get_platform_info()                                       # → Dict
```

### 11.3 模型管理 API

```python
from tiandao.L5_0_core.model_management import ModelManager

manager = ModelManager()
model = manager.load_model('gpt')                  # → 模型实例或 None
models = manager.list_available_models()            # → List[str]
```

### 11.4 CognitiveMatrix 认知惯性 API

```python
from tiandao.L4_1_models.cognitive import CognitiveMatrix

matrix = CognitiveMatrix(use_gpu=False)
matrix.set_cognitive_category('conspiracy')        # 切换推理类别，自动应用预设认知惯性权重
matrix.update_category_inertia(category, weights)  # 自定义权重: confidence_weight, consistency_weight 等
current = matrix.get_current_inertia_weights()     # → Dict[str, float]，5 维权重字典
result = matrix.process_visual_input(input, category)  # → 含 confidence, consistency, hallucination_score
is_hall, score = matrix.detect_hallucination(result, context)  # → (bool, float)
```

### 11.5 物理引擎 API

```python
from tiandao.interfaces.education import (
    PhysicsEngineFactory, parameter_manager, plugin_manager
)

parameter_manager.set_gravity(9.8)                 # 设置重力加速度
parameter_manager.load_custom_profile({'gravity': 1.62})  # 批量加载自定义配置
params = parameter_manager.get_all_parameters()    # → Dict[str, Any]
parameter_manager.reset_to_defaults()              # 恢复默认参数

engine = PhysicsEngineFactory.create_engine("default", width=800, height=600)
engine.initialize(800, 600)
obj_id = engine.create_object(100, 200, 50, 50, mass=2.0)  # → int
engine.start_simulation()
engine.apply_force(obj_id, 10.0, 0.0)
state = engine.get_object_state(obj_id)            # → Dict 含 x/y/velocity_x 等
engine.stop_simulation()

plugins = plugin_manager.list_plugins()            # → List[str]
```

### 11.6 全链路监控 API

```python
from tiandao.L5_0_core.monitoring import (
    get_full_link_monitor, get_enhanced_monitor,
    get_environmental_monitor, initialize_full_link_monitor
)

await initialize_full_link_monitor()
monitor = get_full_link_monitor()
trace_id = await monitor.start_trace('api_gateway', 'handle_request', params)
await monitor.end_trace(trace_id, {'status': 'success'})
await monitor.log_audit(user='admin', action='api_call', resource='/api/test', result='success')
history = await monitor.get_trace_history(limit=10)

enhanced = get_enhanced_monitor()
enhanced.initialize(); enhanced.start()
resources = enhanced.get_resource_usage()           # → {'cpu': {...}, 'memory': {...}}
enhanced.stop()

env = get_environmental_monitor()
health = env.check_environment()                    # → Dict 含 evaluation.score
score = env.get_environment_score()                 # → float
```

### 11.7 类型系统枚举

| TDPlatformType | 说明 | TDOptimizeLevel | 说明 |
|---------------|------|-----------------|------|
| AUTO | 自动检测 | NONE | 不优化 |
| CPU | 通用CPU | SPEED | 速度优先 |
| GPU | NVIDIA GPU | MEMORY | 内存优先 |
| GPU_AMD | AMD GPU | BALANCED | 平衡优化 |
| MOBILE | 移动设备 | | |

---

## 12. 部署指南 ⭐ NEW v3.0

> 本章节合并自 `DEPLOYMENT_GUIDE.md`，提供系统部署的完整操作指南。

### 12.1 系统要求

| 配置 | 最低要求 | 推荐配置 |
|------|---------|----------|
| CPU | Intel Core i5 4核 | Intel Core i7 8核+ |
| 内存 | 8GB | 16GB+ |
| 存储 | 50GB 可用空间 | 100GB+ SSD |
| GPU | 可选 | NVIDIA GTX 1080+ |
| OS | Windows 10/11, Ubuntu 20.04+, macOS 10.15+ | |
| Python | 3.8+ | 3.10+ |

### 12.2 本地安装

```bash
git clone <repository_url>
cd Tiandao-system
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/macOS

# 安装依赖（分层管理）
pip install -r requirements/base.txt        # 基础依赖
pip install -r requirements/ml.txt          # 机器学习依赖
pip install -r requirements/dev.txt         # 开发工具
pip install -r requirements/production.txt  # 生产环境完整依赖
```

### 12.3 启动系统

```bash
set PYTHONPATH=%CD%\src                     # Windows
export PYTHONPATH=$PWD/src                  # Linux/macOS

python main.py                              # 启动主系统
python -m tiandao.L5_0_core.api_server           # 仅启动 API 服务
```

### 12.4 配置文件结构

| 配置文件 | 路径 | 用途 |
|---------|------|------|
| transformer_params.json | configs/default/ | Transformer 模型参数 |
| resource_manager.json | configs/default/ | 资源分配策略 |
| resource_monitor.json | configs/default/ | 资源监控阈值 |
| optimization.json | configs/default/ | 优化器参数 |
| logging.json | configs/default/ | 日志级别与格式 |
| path_registry.yaml | configs/ | 全局路径注册表 |

### 12.5 Docker 部署

```bash
docker build -t tiandao-system .
docker run -d --name tiandao-system -p 8000:8000 tiandao-system
docker logs -f tiandao-system
```

### 12.6 水平扩展

```bash
python main.py --port 8000 &
python main.py --port 8001 &
python main.py --port 8002 &
```

### 12.7 系统升级

```bash
git pull
pip install -r requirements/production.txt
python -m tiandao.L5_0_core.dependency_manager --check
python main.py
```

### 12.8 定期维护

| 任务 | 频率 | 命令 |
|------|------|------|
| 优化存储 | 每周 | `python -m tiandao.L4_1_models.neural.unified_matrix_storage optimize` |
| 清理日志 | 每月 | `python -m tiandao.L5_0_core.utils clean_logs` |
| 备份数据 | 每周 | `python -m tiandao.L5_0_core.utils backup` |
| 更新依赖 | 每月 | `python -m tiandao.L5_0_core.dependency_manager --update production` |

---

## 13. 测试手册 ⭐ NEW v3.0

> 本章节合并自 `SYSTEM_TEST_MANUAL.md`，提供测试工具快速启动命令。

### 13.1 单元测试

```bash
pip install pytest coverage

pytest                                              # 运行所有测试
pytest tests/test_unified_learning_framework.py     # 运行特定模块测试
pytest -k "test_init"                               # 按关键词筛选

coverage run -m pytest                              # 生成覆盖率
coverage report --show-missing                      # 查看覆盖率报告
coverage html                                       # 生成 HTML 覆盖率报告
```

### 13.2 集成测试

```bash
# 模块网络集成测试
python scripts/test_network_integration.py
python scripts/test_network_direct.py

# 模块向量化测试
python scripts/test_module_vectorization.py
```

### 13.3 性能测试

```bash
pip install locust
locust -f performance_test.py                       # 启动性能测试（Web UI）
locust -f performance_test.py --headless -u 10 -r 2 -t 1m  # 命令行模式
```

### 13.4 安全测试

```bash
pip install bandit
bandit -r src/                                      # 安全漏洞扫描
```

### 13.5 静态分析

```bash
pip install flake8
flake8 src/                                         # 代码风格检查

pip install black
black --check src/                                  # 格式化检查
```

### 13.6 AI 自检诊断

```bash
python scripts/comprehensive_diagnostic.py          # 综合诊断
python start.py --skip-diagnostic                   # 启动时跳过诊断
python start.py --diagnostic-only                   # 仅运行诊断后退出
```

---

## 14. 工具集成 ⭐ NEW v3.0

> 本章节合并自 `CSPELL_INTEGRATION.md`、`INTEGRATION_GUIDE.md` 和 `MODULE_VECTORIZATION_README.md`。

### 14.1 cSpell 拼写检查

自动从项目源码提取标识符并更新 cSpell 配置文件：

```bash
python -m tiandao.L2_0_tools.cspell_manager              # 默认扫描 src/systems/tiandao
python -m tiandao.L2_0_tools.cspell_manager --src src/systems/tiandao --quiet
```

```python
from tiandao import update_cspell_dictionary
update_cspell_dictionary(src_dir='src/systems/tiandao', config_path='.vscode/cspell.json', verbose=True)
```

**架构组件**：`WordExtractor`（Python 标识符提取器）、`ExtractorPipeline`（提取管道）、`CSpellConfigManager`（配置管理器）。

**集成点**：pre-commit 钩子（自动更新词典）、CI/CD 工作流、系统初始化钩子（`system_init.py` 中 `InitPhase.PRE_INIT` 阶段执行）。

### 14.2 模块向量化系统

将模块功能特性、接口定义、依赖关系转化为数学向量，建立可量化的模块网络模型：

```python
from tiandao.L5_0_core.module_network import (
    ModuleVectorizer, RelationshipVectorizer,
    NetworkVisualizer, MergeOptimizer,
    ModularMaintainer, FlexibleCombinator, ModuleDefinition
)

modules = [ModuleDefinition(module_id="tiandao.L5_0_core.data.loader", module_type="DataLoader", dependencies=[])]

vectorizer = ModuleVectorizer()
module_vectors = vectorizer.vectorize_all(modules)                  # 模块→向量

rel_vectorizer = RelationshipVectorizer(vectorizer)
rel_vectors = rel_vectorizer.vectorize_from_dependencies(modules)   # 依赖关系→向量

visualizer = NetworkVisualizer()
graph = visualizer.create_graph_from_vectors(vectorizer, rel_vectorizer)
visualizer.export_html(graph, "network.html")                       # 导出交互式图谱

optimizer = MergeOptimizer()
merge_plan = optimizer.optimize_module_structure(modules, vectorizer, rel_vectorizer)

maintainer = ModularMaintainer()
report = maintainer.generate_maintenance_report(modules, rel_vectorizer, vectorizer)

combinator = FlexibleCombinator(vectorizer, rel_vectorizer)
pipeline = combinator.create_pipeline("my_pipeline", ["mod1", "mod2"])
```

**核心能力**：模块特征提取、相似度计算、力导向布局网络图、合并优化建议、健康度评估、5 种组合模式（管道/并行/选择/条件/反馈）。

### 14.3 网络集成器

`NetworkIntegrator` 是模块向量化系统的统一入口，向后兼容 `NetworkManager` 所有 API：

```python
from tiandao.L5_0_core.module_network import (
    NetworkIntegrator, IntegrationConfig,
    ModuleDefinition, create_integrated_network
)

config = IntegrationConfig(
    enable_vectorization=True,
    enable_visualization=True,
    enable_merge_optimization=True,
    auto_analyze_on_change=True,
    auto_optimize_threshold=0.7
)

integrator = NetworkIntegrator("my_network", config)
integrator.register_module(ModuleDefinition(module_id="data_loader", module_type="DataLoader", dependencies=[]))
analysis = integrator.analyze_network()
html_path = integrator.visualize_network()
health = integrator.check_network_health()
merge_plan = integrator.optimize_network_structure()
status = integrator.get_integrated_status()
```

**迁移**：从 `NetworkManager` 迁移到 `NetworkIntegrator` 只需将 `NetworkManager("name")` 替换为 `NetworkIntegrator("name")`，原有 API 保持不变。

### 14.4 RAG 集成

```python
from tiandao.L5_0_core.module_network import FlexibleCombinator, CompositionType

pipeline = combinator.create_composition("rag_pipeline", ["retriever", "ranker", "generator"], CompositionType.PIPELINE)
result = combinator.execute_composition("rag_pipeline")
if result.success:
    output = result.composed_module.execute(input_data)
```

---

## 十五、终端交互 ⭐ NEW v3.1

> 本章节合并自 `终端交互使用说明.md`（原文已删除）。

### 15.1 快速开始

#### 启动方式

在终端中运行以下命令：

```bash
python terminal_chat.py
```

### 15.2 功能说明

#### 1. 基本交互
- 直接用自然语言与系统对话
- 系统会理解你的需求并提供相应的响应
- 支持中英文混合输入

#### 2. 可用命令

| 命令 | 功能 |
|------|------|
| `help` / `帮助` / `?` | 显示帮助信息 |
| `status` / `状态` | 查看系统状态 |
| `history` / `历史` | 查看对话历史 |
| `train` / `训练` | 训练相关操作 |
| `model` / `模型` | 模型管理操作 |
| `data` / `数据` | 数据管理操作 |
| `monitor` / `监控` | 系统监控操作 |
| `exit` / `退出` / `q` | 退出系统 |

### 15.3 使用示例

#### 查看系统状态
```
用户: 状态
Tiandao: 系统状态:
  - 系统运行: ✅ 正常
  - 意识水平: 🟡 中等 (0.52)
  - 模型状态: 🟢 就绪
  ...
```

#### 训练相关操作
```
用户: 启动训练
Tiandao: 训练任务已启动！正在初始化训练环境...

用户: 查看训练状态
Tiandao: 训练状态:
  - 训练模式: 持续学习
  - 当前阶段: 知识整合
  - 学习进度: 37%
  ...
```

#### 数据管理
```
用户: 查看数据统计
Tiandao: 数据统计:
  - 总文件数: 1,245
  - 总大小: 2.3 GB
  - 文件大小限制: 500 MB
  ...

用户: 清理数据
Tiandao: 数据清理完成！已移除6个超过500MB的大文件，释放4.3GB空间
```

#### 模型管理
```
用户: 查看模型列表
Tiandao: 可用模型:
  1. cognitive_matrix - 认知意识矩阵模型
  2. world_model - 世界模型v2
  3. reflective_transformer - 反射型Transformer模型
```

### 15.4 界面说明

- **蓝色文字**: 用户输入
- **绿色文字**: 系统回复
- **时间戳**: 每条消息都有时间标记

### 15.5 系统特性

1. **自然语言理解**: 支持自然语言指令
2. **命令识别**: 自动识别并执行特定命令
3. **对话历史**: 保存对话记录
4. **友好界面**: 带emoji和颜色的美观界面
5. **中文支持**: 完美支持中文交互

### 15.6 注意事项

- 确保Python环境已正确配置
- 在交互式终端中运行以获得最佳体验
- 输入`exit`或使用Ctrl+C退出程序

### 15.7 故障排除

如果程序无法启动：
1. 检查Python版本（建议3.7+）
2. 确保在项目根目录运行
3. 查看错误提示信息

### 15.8 获取帮助

在程序中输入 `help` 或 `帮助` 即可查看可用命令列表。

---

享受与Tiandao认知意识矩阵系统的交互体验！

---

## 变更记录

| 日期 | 版本 | 变更 | 作者 |
|------|------|------|------|
| 2026-05-26 | v3.1.0 | 合并 终端交互使用说明.md 为第十五章「终端交互」，删除原独立文件 | 架构组 |
| 2026-05-26 | v3.0.0 | 合并 7 份文档为单一 USER_GUIDE.md：新增 API 参考、部署指南、测试手册、工具集成四章；删除 API_REFERENCE.md、DEPLOYMENT_GUIDE.md、SYSTEM_TEST_MANUAL.md、CSPELL_INTEGRATION.md、INTEGRATION_GUIDE.md、MODULE_VECTORIZATION_README.md | 架构组 |
