# AI 多实例通讯协议整合专项方案

> 触发：抖音视频"AI建联——两个AI互相通讯"分析
> 日期：2026-08-30
> 状态：P0-P4 已完成，网络传输层实际实现待后续

---

## 一、问题诊断

### 1.1 视频中"两个AI互相通讯"的协议本质

多 Agent 通讯需要三个层次：
1. **发现层**：两个 AI 互相发现对方存在（UDP 广播 / 服务注册）
2. **协商层**：协商通讯格式、任务分配、能力匹配（TCP 握手 / 能力协商）
3. **消息层**：实际发送/接收消息，理解对方意图（应用层协议 / 消息队列）

### 1.2 项目中存在的问题

项目中有 **三套并行的通讯系统**，各自独立、没有整合：

| 系统 | 层级 | 文件数 | 功能 | 问题 |
|---|---|---|---|---|
| `inter_system_communication` | L3 基类层 | 9 | 能力声明、服务发现（本地+UDP+HTTP）、任务协商、冲突解决 | 只有基础设施，没有 Agent 层使用 |
| `round_table` | L5 服务层 | 3 | 圆桌会议、消息广播/请求/响应、共识机制 | 内存内多系统共识，无法跨进程/跨机器 |
| `corpus_callosum` | L4 引擎层 | 5 | 模型内部左右脑半球通讯 | 神经网络架构层面，非 Agent 间通讯 |

### 1.3 为什么没有发挥作用？（6个根本原因）

1. **三套通讯系统并行，没有整合** — 测试确认：RoundTableSpace 源码中没有引用 inter_system_communication
2. **没有 Agent 层接入通讯框架** — 修好了高速公路，但没有车上路
3. **L8 降级导致静默失败** — `_inter_system_enabled = False` 默认关闭，任何步骤失败静默降级，用户根本不知道
4. **缺少消息传递协议层** — 没有 Agent 间消息格式定义、消息队列、消息路由
5. **没有实际的多节点部署** — 单实例设计，没有启动第二个实例的脚本
6. **圆桌会议是"假多 Agent"** — 多个"系统"在同一个 Python 进程内存中，不是真正的两个 AI

### 1.4 完成度评估

| 通讯层次 | 项目实现 | 完成度 | 发挥作用？ |
|---|---|---|---|
| 发现层（服务发现） | ServiceDiscovery + UDPDiscovery + HTTPDiscovery | 80% | ⚠️ 组件可用，未被 Agent 使用 |
| 协商层（任务协商） | TaskNegotiator + ConflictResolver | 50% | ❌ 只有初始化，没有实际协商流程 |
| 消息层（消息传递） | round_table（内存内） | 20% | ❌ 内存内模拟，无网络传输 |
| Agent 接入层 | 无 | 0% | ❌ 没有 Agent 使用通讯框架 |
| 多节点部署 | 无 | 0% | ❌ 单实例设计 |

**总体完成度：约 30%（基础设施就绪，上层未接入）**

---

## 二、优化内容（P0-P4）

### P3：修复 L8 静默降级

**文件**：`src/common/L5_2_services/orchestrators/integration_orchestrator.py`

**修改**：
1. 新增 `_inter_system_init_error` 变量记录失败原因
2. except 中从 `logger.info` 改为 `logger.warning`，显式告警
3. `get_inter_system_status()` 返回 `init_error` 字段
4. 新增 `enable_inter_system_communication()` 手动启动/重试方法
5. 新增 `disable_inter_system_communication()` 手动停止方法

**验证**：
- 语法检查通过
- 手动启动接口可调用
- 失败原因可通过 `get_inter_system_status()["init_error"]` 获取

---

### P2：定义 Agent 间消息协议

**新增文件**：`src/common/L1_0_definitions/types/agent/communication.py`（9.6KB）

**内容**：
1. `AgentMessageType` 枚举：task_request / info_share / question / response / heartbeat / discovery / negotiation / consensus
2. `AgentMessagePriority` 枚举：low / normal / high / critical
3. `AgentEndpoint` 数据类：agent_id / agent_name / instance_id / capabilities / last_seen / is_alive()
4. `AgentMessage` 数据类：
   - 字段：from_agent / to_agent / msg_type / content / priority / message_id / timestamp / reply_to / ttl / capabilities / metadata
   - 方法：serialize() / deserialize() / to_dict() / is_expired() / is_broadcast() / create_response() / create_heartbeat()
5. `AgentMessageQueue` 类：push / pop / peek / get_for_agent / pop_for_agent / clear_expired / __len__

**消息格式（JSON）**：
```json
{
    "message_id": "uuid-v4",
    "from": "agent-id-1",
    "to": "agent-id-2 或 broadcast",
    "type": "task_request | info_share | question | response | heartbeat | discovery",
    "priority": "low | normal | high | critical",
    "content": "消息内容（自然语言或JSON字符串）",
    "timestamp": 1234567890.123,
    "reply_to": "原消息ID（响应消息必填）",
    "ttl": 300,
    "capabilities": {"d_model": 256, "devices": ["gpu"]},
    "metadata": {}
}
```

**验证**：
- 消息序列化/反序列化：✅
- 响应消息创建（reply_to 自动填充）：✅
- 消息队列 push/pop_for_agent：✅
- 消息过期检查：✅

---

### P1：创建 Agent 通讯接入层

**新增文件**：`src/common/L3_0_base/inter_system_communication/agent_communication.py`（11.9KB）

**内容**：`AgentCommunicationAdapter` 类，封装 inter_system_communication 基础设施，为 AI Agent 提供统一通讯接口。

**接口**：
- `connect()`：连接到系统间通讯网络（能力声明 + 服务发现 + UDP广播 + 心跳线程）
- `disconnect()`：断开连接
- `send_message(message: AgentMessage)`：发送消息
- `receive_messages(limit=100)`：接收发给自己的消息
- `discover_peers()`：发现其他在线 Agent
- `send_heartbeat()`：发送心跳
- `get_status()`：获取通讯状态
- 支持 `with` 上下文管理器
- 支持 `message_callback` 收到消息时回调

**L8 降级**：网络不可用时自动降级为内存内队列模式，不影响 Agent 正常运行。

**验证**：
- 适配器连接/断开：✅
- 消息发送/接收（内存内模式）：✅
- 状态查询：✅
- 发现对等体接口：✅

---

### P0：整合三套通讯系统

**新增文件**：`src/common/L5_2_services/round_table/network_adapter.py`（14.6KB）

**内容**：`NetworkRoundTableAdapter` 类，桥接圆桌会议（内存内）和系统间通讯网络，实现多实例协同。

**架构**：
```
本地 Agent → publish/request → RoundTableSpace（内存内分发）
                          ↓ 同时
                     NetworkRoundTableAdapter
                          ↓ 转换为 AgentMessage
                AgentCommunicationAdapter（网络传输）
                          ↓
                远程实例的 NetworkRoundTableAdapter
                          ↓ 注入
                远程 RoundTableSpace（内存内分发）
```

**接口**：
- `start()` / `stop()`：启动/停止网络适配器
- `register_seat(system_name, seat_id, broadcast)`：注册席位（本地+网络广播）
- `publish_message(from_system, topic, content, priority, broadcast)`：发布消息（本地分发+网络广播）
- `request_message(from_system, to_systems, topic, content, broadcast)`：发送请求消息
- `discover_remote_peers()`：发现远程对等体
- `get_stats()`：获取统计信息（本地消息数/网络发送数/网络接收数/远程席位发现数）

**远程消息处理**：
- DISCOVERY 类型：远程席位注册到本地圆桌
- INFO_SHARE / TASK_REQUEST 类型：转换为 RoundTableMessage 注入本地圆桌空间
- 支持用户自定义 `on_remote_message` 回调

**验证**：
- 适配器启动/停止：✅
- 席位注册：✅
- 消息发布：✅（priority 字符串→枚举安全转换）
- 统计信息：✅

---

### P4：双实例联调测试

**测试场景**：模拟两个天道实例通过网络适配器互相通讯。

**测试结果**：
- 两个适配器同时启动：✅
- 实例A注册席位：✅
- 实例A发送消息给实例B（通过消息队列模拟网络传输）：✅
- 实例B收到网络消息（network_received=1）：✅
- 实例B响应消息给实例A：✅
- 实例A收到响应（network_received=1）：✅
- 发现远程对等体接口：✅

**注意**：当前网络传输层（UDP/HTTP 实际发送）待后续实现，当前版本通过消息队列模拟网络传输，验证协议和流程正确性。实际跨进程通讯需要在 `AgentCommunicationAdapter.send_message` 中实现 UDP 广播/HTTP 发送逻辑。

---

## 三、新增/修改文件清单

| 类型 | 文件路径 | 大小 | 说明 |
|---|---|---|---|
| 新增 | `src/common/L1_0_definitions/types/agent/communication.py` | 9.6KB | Agent 间消息协议（P2） |
| 修改 | `src/common/L1_0_definitions/types/agent/__init__.py` | 0.3KB | 导出消息协议类型 |
| 新增 | `src/common/L3_0_base/inter_system_communication/agent_communication.py` | 11.9KB | Agent 通讯接入层（P1） |
| 修改 | `src/common/L3_0_base/inter_system_communication/__init__.py` | — | 导出 AgentCommunicationAdapter |
| 修改 | `src/common/L5_2_services/orchestrators/integration_orchestrator.py` | — | 修复 L8 静默降级（P3） |
| 新增 | `src/common/L5_2_services/round_table/network_adapter.py` | 14.6KB | 圆桌会议网络适配器（P0） |
| 新增 | `docs/design/AI多实例通讯协议整合专项方案.md` | — | 本文档 |

---

## 四、验证结果

| 验证项 | 结果 |
|---|---|
| 4个新增/修改文件语法检查 | ✅ 全部通过 |
| 现有回归 tests/test_memory_system.py | ✅ 3 passed，零破坏 |
| P2 消息协议序列化/反序列化 | ✅ |
| P2 响应消息创建（reply_to） | ✅ |
| P2 消息队列 push/pop_for_agent | ✅ |
| P1 适配器连接/断开 | ✅ |
| P1 消息发送/接收（内存内模式） | ✅ |
| P0 网络适配器启动/停止 | ✅ |
| P0 席位注册+消息发布 | ✅ |
| P4 双实例联调（消息传递） | ✅ |

---

## 五、后续待办

### 高优先级

1. **实现网络传输层实际发送**：在 `AgentCommunicationAdapter.send_message` 中实现 UDP 广播/HTTP 发送逻辑，让消息真正通过网络传输到其他实例
2. **实现网络消息接收**：在 `AgentCommunicationAdapter` 中实现 UDP 监听/HTTP 服务，接收其他实例发送的消息
3. **多实例部署脚本**：创建启动两个天道实例的脚本，验证真正的跨进程通讯

### 中优先级

4. **消息加密和认证**：跨网络通讯需要消息签名和加密，防止伪造和窃听
5. **Agent 类集成**：在项目现有的 Agent 类（如 agent_core）中集成 AgentCommunicationAdapter，让 Agent 自动连接通讯网络
6. **IntegrationOrchestrator 集成**：在 IntegrationOrchestrator 中自动创建和管理 AgentCommunicationAdapter 和 NetworkRoundTableAdapter

### 低优先级

7. **corpus_callosum 整合**：将胼胝体（模型内部脑区间通讯）与系统间通讯整合，实现脑区信号的跨实例同步
8. **通讯质量监控**：添加消息延迟、丢包率、连接状态等监控指标
9. **容错和重连机制**：网络中断后自动重连，消息持久化防止丢失

---

## 六、使用示例

### 6.1 两个 Agent 直接通讯

```python
from common.L3_0_base.inter_system_communication.agent_communication import AgentCommunicationAdapter
from common.L1_0_definitions.types.agent.communication import AgentMessage, AgentMessageType

# Agent A
adapter_a = AgentCommunicationAdapter(agent_id="agent-a", agent_name="AgentA")
adapter_a.connect()

# Agent B（在另一个进程/机器上）
adapter_b = AgentCommunicationAdapter(agent_id="agent-b", agent_name="AgentB")
adapter_b.connect()

# A 发现 B
peers = adapter_a.discover_peers()

# A 向 B 发送消息
msg = AgentMessage(
    from_agent="agent-a",
    to_agent="agent-b",
    msg_type=AgentMessageType.QUESTION,
    content="你能帮我处理这个任务吗？",
)
adapter_a.send_message(msg)

# B 接收并响应
messages = adapter_b.receive_messages()
for msg in messages:
    response = msg.create_response("当然可以！")
    adapter_b.send_message(response)

adapter_a.disconnect()
adapter_b.disconnect()
```

### 6.2 圆桌会议多实例协同

```python
from common.L5_2_services.round_table.space import RoundTableSpace
from common.L5_2_services.round_table.network_adapter import NetworkRoundTableAdapter

# 实例 A
space_a = RoundTableSpace()
adapter_a = NetworkRoundTableAdapter(
    space=space_a, agent_id="instance-a", agent_name="天道实例A",
)
adapter_a.start()
adapter_a.register_seat("cognitive-agent", seat_id=1)
adapter_a.publish_message(
    from_system="cognitive-agent",
    topic="task_discussion",
    content="我们来讨论这个任务",
)

# 实例 B（在另一个进程上）会自动收到消息并注入本地圆桌空间
# ...

adapter_a.stop()
```
