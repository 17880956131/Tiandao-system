# P3-F6：全脑推理与训练性能基准测试专项方案

> **文档版本**：v1.0  
> **创建日期**：2026-07-16  
> **优先级**：P3（测试与收尾阶段）  
> **前提**：P2-C（权重统一）完成后执行更准确  
> **关联文档**：TASK_ROADMAP_REMAINING.md §五

---

## 一、问题陈述

当前项目缺少系统化的性能基准测试。已知信息：
- 模型参数：5,388,255（27 个参数组）
- 单次 `train_step()` 平均耗时取决于传感器采集（1-2 秒级等待）
- 纯推理（lm_forward）耗时未知
- 显存占用（CPU 模式）≈ 32GB RAM，GPU 模式未测
- 无吞吐量（tokens/s）数据

## 二、测试目标

建立 **性能基准档案**，实现三个目标：
1. **量化基线**：记录当前性能数字
2. **回归检测**：后续改动可通过 re-run 基准测试检测性能退化
3. **优化指导**：识别瓶颈（模型/sensor/I/O）指导优化方向

## 三、任务拆解

### 3.1 `P3-F6-1`：推理性能基准 — 难度: 低，工作量: 0.3d

**产物**：`tests/perf/test_inference_perf.py`

```python
class TestInferencePerformance:
    """推理性能基准"""

    def test_lm_forward_latency(self, orchestrator):
        """单次 lm_forward 延迟"""
        # 预热 3 次，测 10 次取中位数
        # 记录: P50/P95/P99 延迟 (ms)

    def test_lm_forward_throughput(self, orchestrator):
        """吞吐量: tokens/s"""
        # 固定输入 128 tokens，批量推理测 throughput

    def test_memory_footprint(self, orchestrator):
        """内存占用"""
        # torch.cuda.memory_allocated() (GPU)
        # psutil.Process.memory_info().rss (CPU)
```

**指标**：
| 指标 | 当前值（待测） | 目标 |
|------|:----------:|:----:|
| lm_forward P50 延迟 | ? | < 500ms |
| lm_forward P95 延迟 | ? | < 1000ms |
| 吞吐量 (tokens/s) | ? | > 100 |
| CPU RAM 占用 | ~32GB | 记录基线 |

### 3.2 `P3-F6-2`：训练性能基准 — 难度: 低，工作量: 0.3d

**产物**：`tests/perf/test_training_perf.py`

```python
class TestTrainingPerformance:
    """训练性能基准"""

    def test_train_step_latency_pure_text(self, orchestrator):
        """纯文本训练步延迟（无传感器）"""
        # 禁用传感器采集，测纯文本 train_step() 的延迟

    def test_train_step_latency_multimodal(self, orchestrator):
        """多模态训练步延迟（含传感器）"""
        # 启用传感器，测完整 train_step() 延迟

    def test_gradient_computation_time(self, orchestrator):
        """梯度计算时间（forward + backward 占比）"""
        # 分别在 forward 和 backward 前后打点

    def test_optimizer_step_time(self, orchestrator):
        """优化器更新耗时"""
```

**指标**：
| 指标 | 当前值（待测） | 预估 |
|------|:----------:|:----:|
| train_step 纯文本 | ? | < 200ms |
| train_step 多模态 | ? | 1-2s（传感器等待主导） |
| forward 占比 | ? | ~60% |
| backward 占比 | ? | ~30% |
| optimizer 占比 | ? | ~10% |

### 3.3 `P3-F6-3`：课程学习吞吐量基准 — 难度: 低，工作量: 0.2d

**产物**：`tests/perf/test_curriculum_perf.py`

```python
class TestCurriculumPerformance:
    """5阶段课程学习吞吐量"""

    def test_full_epoch_throughput(self, orchestrator):
        """完整 epoch（5阶段各10步）总时长和 loss 变化"""
        # 记录 wall clock time + loss curve

    def test_phase_transition_cost(self, orchestrator):
        """阶段切换开销（checkpoint save + weight stacking）"""
```

**指标**：
| 指标 | 当前值（待测） |
|------|:----------:|
| 50 步训练总时长 | ? |
| 单步平均 (含传感器) | ? |
| 阶段切换开销 | ? |

### 3.4 `P3-F6-4`：基准报告自动生成 — 难度: 低，工作量: 0.2d

**产物**：`scripts/perf_benchmark.py`

**功能**：
```bash
python scripts/perf_benchmark.py --output data/benchmarks/perf_v1.0.0.json

# 输出:
# {
#   "version": "1.0.0",
#   "timestamp": "2026-07-16T...",
#   "hardware": {"cpu": "i7-...", "ram": "32GB", "gpu": "None"},
#   "inference": {"p50_ms": 320, "p95_ms": 480, "tokens_per_sec": 150},
#   "training": {"pure_text_ms": 180, "multimodal_ms": 1200},
#   "curriculum": {"50_steps_sec": 45.2, "checkpoint_ms": 320}
# }
```

**验收**：运行 `python scripts/perf_benchmark.py` 产出 JSON，可作为后续性能回归的基线

---

## 四、依赖

```
P3-F6-1（推理基准）→ P3-F6-2（训练基准）→ P3-F6-3（课程吞吐）→ P3-F6-4（报告生成）
```

**前置依赖**：P1-B5（端到端训练验证）——确保被测代码可运行。

## 五、注意事项

- 所有测试应在无其他负载的环境下运行
- 需记录硬件配置（CPU型号、RAM、是否有GPU）
- 作为回归测试，应在重大修改后重新运行

## 六、交付物

| 文件 | 类型 |
|------|:----:|
| `tests/perf/test_inference_perf.py` | 性能测试 |
| `tests/perf/test_training_perf.py` | 性能测试 |
| `tests/perf/test_curriculum_perf.py` | 性能测试 |
| `scripts/perf_benchmark.py` | 基准运行脚本 |
| `data/benchmarks/perf_v1.0.0.json` | 基准数据 |

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*10/10测试通过, 基线: 推理0.49ms P50/127K tok/s, 训练6.47ms, 课程0.28s/50步, perf_v1.0.0.json已生成*
