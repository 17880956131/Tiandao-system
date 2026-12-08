# 全脑性能基准测试体系规范 v1.0

> **文档版本**：v1.0
> **创建日期**：2026-07-17
> **优先级**：P2（质量基础设施，支撑所有性能优化）
> **配套文件**：`tests/perf/test_performance_benchmark.py`
> **基准数据存储**：`data/experiments/benchmarks/`

---

## 一、为什么需要基准测试体系

### 当前痛点

1. **无量化基线**：不知道当前性能到底是多少
2. **无回归检测**：代码改动后不知道性能是变好还是变坏
3. **瓶颈定位难**：慢了但不知道哪里慢
4. **优化效果不可验证**：做了优化，但说不清加速了多少
5. **跨版本对比难**：不同时期的性能数据无法对比

### 目标

建立 **可重复、可对比、可自动化** 的性能基准测试体系：

| 目标 | 说明 |
|------|------|
| **量化基线** | 建立权威性能数字，作为所有优化的参照点 |
| **回归检测** | 每次提交自动跑基准，发现性能退化及时告警 |
| **瓶颈定位** | 模块化测试，精确定位到哪个模块慢 |
| **优化验证** | 优化前后跑基准，量化加速比 |
| **趋势追踪** | 长期追踪性能趋势，防止缓慢退化 |

---

## 二、基准测试层级

### 五层测试金字塔

```
L5 端到端测试（E2E）
    完整系统推理/训练一步
    数量：少而精（3-5个）
    ↓
L4 子系统测试
    每个脑区/子系统单独测试
    数量：10-20个
    ↓
L3 模块测试
    单个模块/组件性能
    数量：30-50个
    ↓
L2 算子测试
    核心算子性能（矩阵乘、注意力等）
    数量：10-20个
    ↓
L1 微基准（Micro-benchmark）
    基础操作、内存带宽、CPU算力
    数量：5-10个
```

### 各层详细说明

| 层级 | 测试对象 | 粒度 | 运行频率 | 用途 |
|:----:|----------|:----:|:--------:|------|
| L1 微基准 | CPU/内存/IO | 硬件级 | 每月 | 硬件基线、环境验证 |
| L2 算子 | 矩阵乘、注意力、FFN | 算子级 | 每周 | 框架优化验证 |
| L3 模块 | 单个组件（编码器、解码器等） | 模块级 | 每次PR | 瓶颈定位、模块优化验证 |
| L4 子系统 | 脑区/子系统（语言、视觉、认知矩阵） | 子系统级 | 每天 | 架构优化验证 |
| L5 端到端 | 完整推理/训练一步 | 系统级 | 每周 | 整体性能趋势 |

---

## 三、核心性能指标

### 3.1 推理性能指标

| 指标 | 符号 | 单位 | 说明 |
|------|:----:|:----:|------|
| 延迟（P50） | latency_p50 | ms | 中位数延迟 |
| 延迟（P95） | latency_p95 | ms | 95分位延迟 |
| 延迟（P99） | latency_p99 | ms | 99分位延迟（尾延迟） |
| 吞吐量 | throughput | samples/s | 每秒处理样本数 |
| 令牌吞吐 | token_throughput | tokens/s | 每秒处理令牌数（生成任务） |
| 首令牌延迟 | first_token_latency | ms | 第一个token生成时间 |
| 内存占用 | memory_usage | MB | 峰值内存使用 |

### 3.2 训练性能指标

| 指标 | 符号 | 单位 | 说明 |
|------|:----:|:----:|------|
| 单步延迟 | step_time | ms | 一次 train_step 耗时 |
| 前向时间 | forward_time | ms | 前向传播耗时 |
| 反向时间 | backward_time | ms | 反向传播耗时 |
| 优化器时间 | optimizer_time | ms | 优化器更新耗时 |
| 数据加载时间 | data_load_time | ms | 数据加载/预处理耗时 |
| 样本吞吐 | sample_throughput | samples/s | 每秒训练样本数 |
| 令牌吞吐 | token_throughput | tokens/s | 每秒训练令牌数 |
| 梯度覆盖率 | grad_coverage | % | 有梯度的参数占比 |
| 内存占用 | memory_usage | MB | 训练峰值内存 |

### 3.3 模型规模指标

| 指标 | 符号 | 单位 | 说明 |
|------|:----:|:----:|------|
| 总参数量 | total_params | M | 所有可训练参数 |
| 激活值大小 | activation_size | MB | 单次前向激活值大小 |
| 计算量 | flops | GFLOPs | 单次前向计算量 |
| 模型文件大小 | model_size | MB | 权重文件大小 |

---

## 四、基准测试套件设计

### 4.1 测试文件结构

```
tests/perf/
├── conftest.py                    ← pytest 配置、fixture
├── test_micro_benchmarks.py       ← L1 微基准
├── test_operator_benchmarks.py    ← L2 算子基准
├── test_module_benchmarks.py      ← L3 模块基准
├── test_subsystem_benchmarks.py   ← L4 子系统基准
├── test_e2e_benchmarks.py         ← L5 端到端基准
├── test_training_benchmarks.py    ← 训练性能基准
└── utils/
    ├── benchmark_runner.py        ← 基准运行器
    ├── metrics.py                 ← 指标计算
    ├── memory_tracker.py          ← 内存追踪
    └── report_generator.py        ← 报告生成
```

### 4.2 核心测试用例

#### L3 模块基准（核心）

```python
# test_module_benchmarks.py

class TestCoreModules:
    """核心模块性能基准"""

    def test_embedding(self, benchmark, model):
        """嵌入层性能"""
        x = torch.randint(0, 800, (1, 32))
        benchmark(model.layers["embedding"], x)

    def test_four_head_attention(self, benchmark, model):
        """四头注意力性能"""
        x = torch.randn(1, 32, 128)
        benchmark(model.layers["core_encoder"]["fha"], x)

    def test_ffn(self, benchmark, model):
        """前馈网络性能"""
        x = torch.randn(1, 32, 128)
        ffn = model.layers["core_encoder"]
        benchmark(lambda: ffn["ff2"](ffn["act"](ffn["ff1"](x))))

    def test_deep_transformer_stack(self, benchmark, model):
        """深度 Transformer 栈性能"""
        x = torch.randn(1, 32, 128)
        benchmark(model.layers["core_encoder"]["dts"], x)

    def test_vision_encoder(self, benchmark, model):
        """视觉编码器性能"""
        v = torch.randn(1, 3, 64, 64)
        benchmark(model.layers["vision_encoder"], v)

    def test_audio_encoder(self, benchmark, model):
        """音频编码器性能"""
        a = torch.randn(1, 1, 1600)
        benchmark(model.layers["audio_encoder"], a)

    def test_sensory_encoder(self, benchmark, model):
        """感官编码器性能"""
        s = torch.randn(1, 256)
        benchmark(model.layers["sensory_encoder"], s)

    def test_lm_head(self, benchmark, model):
        """语言模型头性能"""
        x = torch.randn(1, 32, 128)
        benchmark(model.layers["lm_head"], x)
```

#### L4 子系统基准

```python
class TestSubsystems:
    """子系统性能基准"""

    def test_language_only_inference(self, benchmark, model):
        """纯语言推理"""
        x = torch.randint(0, 800, (1, 32))
        benchmark(model.forward, x)

    def test_multimodal_inference(self, benchmark, model):
        """多模态推理（语言+视觉+音频）"""
        x = torch.randint(0, 800, (1, 32))
        v = torch.randn(1, 3, 64, 64)
        a = torch.randn(1, 1, 1600)
        benchmark(model.lm_forward, x, v, a)

    def test_cognitive_matrix_update(self, benchmark, cognitive_matrix):
        """认知矩阵更新一次"""
        state = torch.randn(10, 64, 32, 128)
        benchmark(cognitive_matrix.update, state)
```

#### L5 端到端基准

```python
class TestE2E:
    """端到端性能基准"""

    def test_full_inference_step(self, benchmark, orchestrator):
        """完整推理一步（含传感器）"""
        benchmark(orchestrator.inference_step)

    def test_full_training_step(self, benchmark, orchestrator):
        """完整训练一步（含数据加载+前向+反向+优化器）"""
        benchmark(orchestrator.train_step)
```

---

## 五、测试方法论

### 5.1 测量方法

#### 预热机制

```python
def benchmark_with_warmup(fn, warmup=5, runs=20):
    """带预热的基准测试"""
    # 预热：让 CPU 缓存、JIT 等进入稳定状态
    for _ in range(warmup):
        fn()

    # 正式测量
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000)  # ms

    # 统计指标
    latencies.sort()
    return {
        'mean': np.mean(latencies),
        'p50': latencies[len(latencies)//2],
        'p95': latencies[int(len(latencies)*0.95)],
        'p99': latencies[int(len(latencies)*0.99)],
        'min': latencies[0],
        'max': latencies[-1],
        'std': np.std(latencies),
    }
```

#### 时间测量精度

| 操作系统 | 计时器 | 精度 |
|----------|--------|:----:|
| Windows | `time.perf_counter()` | ~100ns |
| Linux | `time.perf_counter()` | ~1ns |
| macOS | `time.perf_counter()` | ~1ns |

### 5.2 内存测量

```python
def measure_memory_usage(fn):
    """测量函数执行的内存占用"""
    import psutil
    process = psutil.Process()

    # GC 清理，获取基线
    import gc
    gc.collect()
    baseline = process.memory_info().rss

    # 执行
    result = fn()

    # 获取峰值
    peak = process.memory_info().rss

    return {
        'baseline_mb': baseline / 1024 / 1024,
        'peak_mb': peak / 1024 / 1024,
        'delta_mb': (peak - baseline) / 1024 / 1024,
    }
```

### 5.3 环境控制

为了保证测试结果可重复，必须控制测试环境：

```python
# conftest.py

def pytest_configure(config):
    """测试前配置环境"""
    import torch

    # 固定线程数
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)

    # 关闭 MKL 动态线程调整
    import os
    os.environ['MKL_DYNAMIC'] = 'FALSE'
    os.environ['OMP_DYNAMIC'] = 'FALSE'

    # 设置确定性算法（但可能更慢）
    # torch.use_deterministic_algorithms(True)

    # 禁用梯度计算（推理测试）
    # 用 fixture 控制
```

### 5.4 基准数据存储

```
data/experiments/benchmarks/
├── latest.json                    ← 最新基准结果（软链接）
├── v1.0_2026-07-01/               ← 版本化结果
│   ├── module_benchmarks.json
│   ├── subsystem_benchmarks.json
│   ├── e2e_benchmarks.json
│   └── training_benchmarks.json
├── v1.1_2026-07-10/
└── trend/                         ← 历史趋势数据
    ├── inference_latency.csv
    ├── training_step_time.csv
    └── memory_usage.csv
```

**基准结果 JSON 格式**：

```json
{
  "version": "1.0",
  "timestamp": "2026-07-17T10:30:00",
  "environment": {
    "os": "Windows 11",
    "cpu": "Intel Core i9-13900K",
    "cores": 24,
    "ram_gb": 64,
    "python_version": "3.11.4",
    "torch_version": "2.3.0",
  },
  "results": {
    "module_benchmarks": [
      {
        "name": "embedding (820x128)",
        "p50_ms": 0.12,
        "p95_ms": 0.18,
        "mean_ms": 0.13,
        "std_ms": 0.02,
        "runs": 20
      }
    ]
  }
}
```

---

## 六、性能回归检测

### 6.1 对比方法

```python
def compare_benchmarks(baseline, current, threshold=0.1):
    """对比基准结果，检测性能退化

    threshold: 0.1 = 退化 10% 告警
    """
    regressions = []
    improvements = []
    for test_name, metrics in current.items():
        if test_name not in baseline:
            continue
        base_val = baseline[test_name]['p50_ms']
        curr_val = metrics['p50_ms']
        delta_pct = (curr_val - base_val) / base_val

        if delta_pct > threshold:
            regressions.append({
                'test': test_name,
                'baseline': base_val,
                'current': curr_val,
                'delta_pct': delta_pct * 100,
                'severity': 'high' if delta_pct > 0.3 else 'medium'
            })
        elif delta_pct < -threshold:
            improvements.append({
                'test': test_name,
                'baseline': base_val,
                'current': curr_val,
                'delta_pct': delta_pct * 100,
            })

    return regressions, improvements
```

### 6.2 告警阈值

| 退化程度 | 阈值 | 动作 |
|----------|:----:|------|
| 轻微退化 | 5-10% | 记录日志，人工关注 |
| 中等退化 | 10-30% | 警告，需要排查 |
| 严重退化 | > 30% | 阻断合并，必须修复 |

### 6.3 CI 集成（可选）

```yaml
# .github/workflows/benchmark.yml
name: Performance Benchmark

on:
  pull_request:
    branches: [ main ]

jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pip install -e .
      - run: pytest tests/perf/ --benchmark-only --benchmark-save=current
      - run: python scripts/compare_benchmarks.py
```

---

## 七、基准报告生成

### 7.1 Markdown 报告

自动生成的基准报告示例：

```markdown
# 性能基准测试报告 v1.0

> 测试时间：2026-07-17 10:30
> 环境：Intel Core i9-13900K / 64GB RAM / PyTorch 2.3.0

## 一、整体概览

| 指标 | 当前值 | 基线 | 变化 |
|------|:------:|:----:|:----:|
| 语言推理延迟（P50） | 1.8 ms | 2.0 ms | ↓10% ✅ |
| 多模态推理延迟（P50） | 22.8 ms | 25.0 ms | ↓8.8% ✅ |
| 训练步延迟 | 22,000 ms | - | - |
| 内存占用 | 32 GB | - | - |

## 二、模块延迟明细

### 核心模型模块

| 模块 | P50 (ms) | P95 (ms) | 占比 |
|------|:--------:|:--------:|:----:|
| DeepTransformerStack | 6.20 | 7.50 | 27% |
| GenerativeVisionEncoder | 2.30 | 2.80 | 10% |
| ...  | ... | ... | ... |

## 三、性能变化

### ✅ 改进

| 测试项 | 基线 | 当前 | 提升 |
|--------|:----:|:----:|:----:|
| embedding | 0.15ms | 0.12ms | 20% |

### ⚠️ 退化

| 测试项 | 基线 | 当前 | 退化 |
|--------|:----:|:----:|:----:|
| vision_encoder | 2.0ms | 2.3ms | 15% |
```

### 7.2 可视化（可选）

```
趋势图：
  延迟
    ▲
    │       ●
    │      / \
    │     /   \   ●
    │    /     \_/ \
    │   /           \...
    │  /
    └───────────────────► 时间
     v1.0  v1.1  v1.2 ...
```

---

## 八、基准测试运行指南

### 8.1 快速运行

```bash
# 运行所有基准测试
pytest tests/perf/

# 只跑模块基准
pytest tests/perf/test_module_benchmarks.py

# 只跑特定测试
pytest tests/perf/test_module_benchmarks.py::TestCoreModules::test_deep_transformer_stack

# 保存基准结果
pytest tests/perf/ --benchmark-save=v1.0
```

### 8.2 运行前检查清单

- [ ] 关闭其他占用 CPU/内存的程序
- [ ] 电源模式设为"高性能"
- [ ] 固定 CPU 频率（关闭睿频/节能）
- [ ] 运行 3 次取最稳定的一次
- [ ] 记录环境信息（CPU、内存、PyTorch版本）

### 8.3 最佳实践

1. **固定输入数据**：每次测试用相同的输入，避免数据差异影响
2. **足够的运行次数**：至少 10 次，取中位数（不是平均值）
3. **预热充分**：至少 3-5 次预热，让缓存/JIT 稳定
4. **GC 清理**：测试前手动 GC，减少内存抖动
5. **多次运行取稳定值**：跑 3 遍，取波动最小的一次
6. **记录环境**：CPU、内存、PyTorch 版本、操作系统

---

## 九、实施路线图

### 第一阶段：基础搭建（P0，0.5天）

| 任务 | 预估时间 | 验收标准 |
|------|:--------:|----------|
| 测试框架搭建（pytest-benchmark） | 0.1d | 可运行基准测试 |
| L3 模块基准（10个核心模块） | 0.2d | 核心模块都有性能数字 |
| L4 子系统基准（3-5个） | 0.1d | 语言/视觉/多模态推理基准 |
| 结果存储与对比工具 | 0.1d | 可与基线对比，输出报告 |

**阶段目标**：建立可用的基准测试体系，有量化基线

### 第二阶段：完善深化（P1，1天）

| 任务 | 预估时间 | 验收标准 |
|------|:--------:|----------|
| L2 算子基准 | 0.3d | 关键算子都有基准 |
| 训练性能基准 | 0.3d | 训练各阶段时间分解 |
| 内存占用测量 | 0.2d | 可测量各模块内存占用 |
| 自动报告生成 | 0.2d | 一键生成 Markdown 报告 |

**阶段目标**：全面覆盖，支持瓶颈定位

### 第三阶段：自动化与趋势（P2，1天）

| 任务 | 预估时间 | 验收标准 |
|------|:--------:|----------|
| CI 集成（可选） | 0.5d | PR 自动跑基准+回归检测 |
| 历史趋势追踪 | 0.3d | 可看性能变化曲线 |
| 性能仪表盘（可选） | 0.5d | 可视化展示性能数据 |

**阶段目标**：自动化、可视化、持续监控

---

> **下一步行动**：先完成第一阶段，用现有 `test_performance_benchmark.py` 为基础，重构为标准的 pytest-benchmark 格式，建立性能基线。
