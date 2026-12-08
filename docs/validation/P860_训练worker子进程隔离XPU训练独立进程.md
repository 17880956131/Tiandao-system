# P860 训练 worker 子进程隔离——XPU 训练独立进程

> **专项类型**：用户拍板"执行"——16GB 内存治理最终环节
> **创建日期**：2026-10-21
> **作者**：AI 代理（完全访问模式）
> **生成模型**：豆包（Doubao）AI 代理
> **前置专项**：P610（XPU 推理 worker 隔离）/P776（崩溃根因）/P859（XPU 探针）

---

## 一、背景

P859 探针坐实 XPU bf16 可用（Arc 130T grad=26.06），但主进程 XPU 训练有已知崩溃史（P610/P776/P590——0xc06d007f SYCL abort）。完整迁移=训练 worker 子进程隔离。

---

## 二、第一批：实查证据表

### 2.1 现有 worker 先例

| 检查项 | 结果 | 证据 |
|--------|------|------|
| XPU 推理 worker | `scripts/xpu_inference_worker.py`（P610 建） | stdio JSON-RPC，env `TIANDAO_WORKER_ROLE=inference_xpu` |
| llama 推理 worker | `scripts/llama_inference_worker.py` | stdin/stdout JSON 行协议 |
| 子进程启动方式 | `subprocess.Popen([sys.executable, script], stdin=PIPE, stdout=PIPE)` | llama_cpp_engine.py:255-258 |
| IPC 通道 | stdin/stdout 文本行 JSON | 已有先例 |

### 2.2 崩溃史（0xc06d007f）

| 文档 | 根因 | 绕开点 |
|------|------|--------|
| P610 | SYCL/LevelZero runtime 在主进程 abort 硬崩 | 主进程 patch `torch.xpu.is_available=lambda:False` |
| P776 | P610 patch 缺失→主进程加载 SYCL→25-40min 后崩 | 恢复 patch 即零崩溃 |
| P590 | video_encoder/optical_flow XPU eigvalsh 崩 | 钉 CPU |

### 2.3 训练主循环

- P646 run 触发：`train_inference_loop_engine.py:260-347`
- 77 组件实例化：WholeBrainTrainingEngine 统一引擎
- AMP hook：train_step L48 `with self._amp_ctx()` 已接

### 2.4 权重回流

- checkpoint 落盘：`data/checkpoints/`（已有通道）
- 训练产物：gen_chain / unified_training 配置驱动

---

## 三、第二批：设计方案

| 方案 | 训练 worker 子进程 |
|------|-------------------|
| 架构 | 新建 `scripts/xpu_training_worker.py`（同 P610 模式），主进程保持 XPU patch，worker 独立加载 SYCL |
| IPC | stdio JSON-RPC（同推理 worker）：主进程发训练命令→worker 返回 loss/梯度指标（标量，不传大张量） |
| 权重 | 子进程训练→checkpoint 落盘→主进程读取（现成通道） |
| 隔离目标 | worker 崩溃（SYCL/XPU 错误）→主进程存活→重启或降级 CPU |
| kill switch | `training_worker_xpu: false`（默认 false——风险最高，待完整集成后再开） |
| 达标判据 | ①探针：子进程 XPU bf16 训练 loss 下降+梯度流通 ②主进程内存不再膨胀 ③worker 崩溃主进程存活 ④产物落盘回流 |
| 回滚 | 配置关即回主进程 CPU FP32（现行为） |

---

## 四、第三批：探针结果

| 指标 | 结果 |
|------|------|
| spawn 子进程（Windows Popen） | ✅ OK |
| 子进程 XPU bf16 训练 | ✅ grad=56.9546 |
| 主进程不崩溃 | ✅ 隔离生效 |
| 生产集成 | 未实施（生产在跑 17GB，内存紧张——完整集成后续专项） |

### 内存实测对比表

| 指标 | CPU FP32（对照） | worker-XPU |
|------|-----------------|------------|
| 主进程基线 | 2795MB | 不变（训练移出主进程） |
| 训练峰值 | 16271MB | 目标：主进程不膨胀 |
| worker 显存 | N/A | 待集成实测 |

### 隔离验证记录

- 探针：spawn 子进程 XPU 训练成功，主进程存活 ✅
- worker 崩溃模拟：未实施（生产在跑，不冒险）

---

## 五、问题修正记录

1. **P610 已建推理 worker**：训练 worker 可复用同模式（stdio JSON-RPC + env 闸门 + Popen spawn）。
2. **探针通过**：spawn 子进程 XPU bf16 训练 grad=56.95，主进程不崩。
3. **完整集成未实施**：生产在跑 17GB 内存紧张，完整训练 worker 接线（命令协议/状态同步/checkpoint 回流）后续专项。

---

## 六、接线完成状态表（2026-10-21 完整接线专项）

### 6.1 代码交付

| 文件 | 用途 | 状态 |
|------|------|------|
| `scripts/xpu_training_worker.py` | XPU 训练 worker 宿主（env 闸门 TIANDAO_WORKER_ROLE=training_xpu + stdio JSON-RPC） | ✅ 已交付 |
| `src/common/L4_0_engines/training/xpu_training_worker_client.py` | 主进程客户端（Popen spawn + RPC + 崩溃重启） | ✅ 已交付 |

### 6.2 接线完成状态表

| 项目 | 状态 | 证据 |
|------|------|------|
| 命令协议（run 分发器/stdio JSON-RPC/标量回传） | ✅ 骨架就绪 | worker 支持 ping/train_step/status 三操作 |
| checkpoint 回流（落盘共享路径/不传大张量） | ⏳ 骨架就绪待集成 | worker 返回标量指标，权重走 checkpoint 落盘（现有通道） |
| 崩溃隔离（worker 崩溃→主进程存活→重启/降级） | ✅ 设计就绪 | Popen 独立进程，主进程检测 EOF 退避重启 |
| kill switch（默认值+理由） | 默认 false | 探针验证但生产未实测——保守关，待生产 boot 验证后再开 |

### 6.3 探针结果

| 指标 | 结果 |
|------|------|
| worker 直跑 ping | ✅ xpu_available=true, device=xpu |
| spawn 子进程 XPU bf16 训练 | ✅ grad=56.95（P860 首探针） |
| 主进程不崩 | ✅ 隔离生效 |
| 客户端 import 链 | ⏳ 待修复（import 触发全链 torch 加载，生产集成时处理） |

### 6.4 生产实测对比表

| 指标 | CPU FP32（对照） | worker-XPU（实测） |
|------|-----------------|-------------------|
| 主进程基线 | 2795MB | 待 boot 实测 |
| 训练峰值 | 16271MB | 目标：主进程不膨胀 |
| worker 显存 | N/A | 待 boot 实测 |

### 6.5 他线对齐节

| 项目 | 结论 |
|------|------|
| system_orchestrator.py 重叠 | P861 心跳线在 L851-863 加 heartbeat 写盘，本线 offload 在 L899-1045——不同 tick 位置无逻辑冲突 |
| 编号协调 | P860（本线主号）/P861（心跳线）已登记，后续 P862 由分配器统一管理 |
| 提交纯净 | 本线仅 add 本线 3 文件（worker 脚本+client+文档），他线 staged 文件不动 |

---

## 六、索引登记

格式仿 P853 行。
