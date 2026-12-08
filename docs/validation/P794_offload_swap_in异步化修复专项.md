# P794 offload swap_in 异步化修复专项

> 溯源署名（规则 U）：作者=豆包 Doubao·组织器子智能体 o_000E4kizgQ6；创建日期=2026-10-19。
> 撞号登记：P793 并发线占用；P792B（并发线训练门补验）与本文 P792_offload 撞号，索引已标注，本文不动。

---

## 一、缺陷实证

运行期演练：POST /api/offload/swap_in/cognitive_matrix_core 主进程 CPU 重负载下耗时 ~180s，客户端 120s 超时断开（操作实际成功但响应丢失）——同步 handler 不适用大组件（4.29GB 反量化+copy_）。swap_out 21.1s 正常不动。

## 二、异步化方案

| 项 | 落点 |
|---|---|
| 202 Accepted | 校验通过（未换出→409；pending 中→409）后立即返回 `{"status":"accepted","pending":true}` |
| 后台线程 | threading.Thread(daemon) 执行换入全链 |
| pending 状态 | 调度器实例 `_swap_in_pending`（str\|None） |
| last 结果 | 调度器实例 `_swap_in_last`（{component,ok,bytes,error,at}） |
| 锁/幂等 | 同组件 pending 中再 POST → 409（读 `_swap_in_pending` 判重） |
| 异常捕获 | 后台 try 进 `_swap_in_last`（failed+error），不抛穿业务路由 |
| status 路由 | GET /api/offload/status 新增 `swap_in_pending` / `swap_in_last` 两字段 |

## 三、改动文件

| 文件 | 改动 |
|---|---|
| `src/common/L5_2_services/api/stream/server/dashboard_offload.py` | swap_in handler 改异步（202+后台线程+pending/last 状态挂调度器实例）；status 加两字段 |

零改动：offload_scheduler.py 核心逻辑、训练热路径、swap_out handler。

## 四、验证记录

- py_compile：exit=0；
- 单元验证（tmp/offload_http_async_verify.py，**10 PASS / 0 FAIL**）：
  - A1 202+pending=true；A2 pending 中重复 409；A3 完成 pending=None+last.ok；
  - A4 完成后再 POST 409；A5 失败仍 202+last.error；A6 status 含 pending/last 字段。

## 五、运行期演练（待重启窗口）

接口改动需主进程重启生效（MainAgent 统一重启后执行）：
1. POST swap_in/cognitive_matrix_core 应秒回 202；
2. 轮询 status 至 swap_in_pending 消失 + swap_in_count+1 + offloaded 移除；
3. 再 POST swap_out 恢复。

**标注：待重启后演练。**

---

## 五点五、运行期演练实证（2026-10-19 08:17 重启后，全 PASS）

### 演练全链时间线
| 组件 | POST 时刻 | 202 秒回 | pending 可见 | 后台完成 | 结果 |
|---|---|---|---|---|---|
| action_executor（小件） | 08:17 后 | **0.13s** | swap_in_pending="action_executor" | 完成 | count 0→1、offloaded 移除、last{ok:true} |
| cognitive_matrix_core（4.29GB 大件） | 08:30:43 | **0.18s** | pending 可见 | **~91s**（08:30:43→08:32:14） | count 1→2、offloaded 清空、last{ok:true,error:null} |

前置：大件先 POST swap_out → 200/0.2s（bytes 4,290,889,676——分片复用快速路径）。

### 缺陷前后对比表
| 维度 | P794 前（同步 handler） | P794 后（异步） |
|---|---|---|
| 响应耗时 | ~180s（客户端 120s 超时断连） | **202 秒回 0.18s** |
| 客户端体验 | 超时断开（操作成功但响应丢失） | 立即 202 + pending 可见 |
| 完成路径 | 阻塞在请求线程 | 后台 ~91s + status 轮询收敛 |
| 幂等 | 409 | 409（不变） |

### 演练结论
**异步化修复运行期实证 PASS**——大件 4.29GB 不再阻塞客户端，202 秒回 + 后台完成 + status 轮询收敛全链通畅。

---

## 六、遗留

- 后台线程未限并发数（当前 1 组件/次，够用）；
- pending 状态在调度器实例，进程重启自动清（无持久化）。
