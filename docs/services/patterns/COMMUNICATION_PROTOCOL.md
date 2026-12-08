# 客户端与联动服务系统通信协议

## 概述

本文档定义了Tiandao认知意识矩阵系统中客户端与联动服务系统之间的通信协议和数据交互标准。该协议确保客户端与服务端之间的通信高效、可靠、安全。

## 协议架构

### 通信层次

```
┌──────────────────────────────────────────────────────┐
│                    应用层                            │
│  ┌────────────────┐  ┌────────────────┐             │
│  │ WebSocket通信   │  │ HTTP API通信    │             │
│  └────────────────┘  └────────────────┘             │
└──────────────────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────┐
│                    传输层                            │
│  ┌────────────────┐  ┌────────────────┐             │
│  │ TCP/IP协议     │  │ WebSocket协议  │             │
│  └────────────────┘  └────────────────┘             │
└──────────────────────────────────────────────────────┘
```

## WebSocket通信协议

### 连接建立

- **连接地址**: `ws://localhost:8765`
- **连接方式**: 持久化WebSocket连接
- **重连策略**: 指数退避算法(最大重连次数:5次)
- **心跳机制**: 每30秒发送一次心跳包

### 消息格式

```json
{
  "type": "request_type",
  "params": {
    "key": "value"
  },
  "timestamp": 1234567890,
  "request_id": "unique_request_id"
}
```

### 请求类型

| 请求类型 | 描述 | 参数 | 响应类型 |
|---------|------|------|---------|
| `system_status` | 获取系统状态 | 无 | `system_status` |
| `data_query` | 查询数据信息 | `{}` | `data_query` |
| `model_control` | 模型控制操作 | `{action: "action_name", ...}` | `model_control` |
| `cognitive_analysis` | 认知分析 | `{text: "分析文本"}` | `cognitive_analysis` |
| `learning_task` | 学习任务 | `{task_type: "task_type"}` | `learning_task` |
| `service_status` | 获取服务状态 | `{service_name: "service_name"}` | `service_status` |
| `service_control` | 服务控制操作 | `{action: "start/stop/restart", service_name: "service_name"}` | `service_control` |

### 响应格式

```json
{
  "type": "response_type",
  "data": {
    "key": "value"
  },
  "timestamp": 1234567890,
  "request_id": "original_request_id"
}
```

### 错误处理

```json
{
  "type": "error",
  "error": "错误信息",
  "error_code": "ERROR_CODE",
  "timestamp": 1234567890,
  "request_id": "original_request_id"
}
```

## HTTP API通信协议

### 基础URL

- **基础地址**: `http://localhost:8080/api`

### API端点

| 端点 | 方法 | 描述 | 请求体 | 响应 |
|------|------|------|--------|------|
| `/status` | GET | 获取系统状态 | N/A | `{"status": "running", "message": "系统运行中"}` |
| `/services` | GET | 获取所有服务状态 | N/A | `{"services": {...}}` |
| `/services/{service_name}` | GET | 获取单个服务状态 | N/A | `{"service": {...}}` |
| `/services/{service_name}/start` | POST | 启动服务 | N/A | `{"success": true, "message": "服务已启动"}` |
| `/services/{service_name}/stop` | POST | 停止服务 | N/A | `{"success": true, "message": "服务已停止"}` |
| `/model_architectures` | GET | 获取模型架构列表 | N/A | `{"architectures": [...]}` |
| `/model_architecture/{model_name}` | GET | 获取模型架构详情 | N/A | `{"architecture": {...}}` |
| `/model/load` | POST | 加载模型 | `{"model_name": "model_name", "parameters": {...}}` | `{"status": "success", "model_id": "model_id"}` |
| `/model/status` | POST | 获取模型状态 | `{"model_id": "model_id"}` | `{"model": {...}}` |

## 数据交互标准

### 服务状态数据结构

```json
{
  "service_name": "api_server",
  "display_name": "API服务器",
  "status": "running",
  "pid": 12345,
  "start_time": 1234567890,
  "port": 8765,
  "health_check_url": "http://localhost:8080/api/status",
  "restart_count": 0,
  "error": null
}
```

### 系统状态数据结构

```json
{
  "is_running": true,
  "components": {
    "api_server": {
      "status": "running",
      "port": 8765
    },
    "web_client": {
      "status": "running",
      "port": 5173
    }
  },
  "timestamp": 1234567890
}
```

### 模型架构数据结构

```json
{
  "name": "cognitive_matrix",
  "type": "cognitive",
  "description": "认知意识矩阵模型",
  "parameters": {
    "matrix_size": "(15, 128)"
  },
  "features": ["自主需求生成", "状态监控", "学习反馈"],
  "methods": ["activate", "compute_demands", "learn_from_experience"],
  "status": "available"
}
```

### 模型状态数据结构

```json
{
  "model_name": "cognitive_matrix",
  "model_id": "cognitive_matrix_123456",
  "status": "running",
  "activity": {
    "total_activity": 0.45,
    "active_modalities": [
      ["视觉感知", 0.7],
      ["听觉感知", 0.3]
    ],
    "most_active_modality": "视觉感知",
    "demands": {
      "energy": 0.45,
      "entropy": 0.32,
      "attention": 0.67,
      "stability": 0.58
    },
    "emergent_demands": [
      {
        "type": "organization",
        "priority": "medium",
        "description": "认知模式过于混乱,需要整理"
      }
    ]
  }
}
```

## 安全标准

### 认证机制

- **API密钥认证**: 使用API密钥进行身份验证
- **令牌认证**: 支持JWT令牌认证
- **权限控制**: 基于角色的访问控制

### 数据安全

- **数据加密**: 敏感数据传输使用TLS加密
- **输入验证**: 所有输入进行严格验证
- **SQL注入防护**: 使用参数化查询
- **XSS防护**: 输出数据进行转义

## 性能优化标准

### 缓存策略

- **客户端缓存**: 30秒缓存有效期
- **服务端缓存**: 60秒缓存有效期
- **缓存失效**: 数据更新时自动失效

### 限流策略

- **请求限流**: 每分钟最多60个请求
- **连接限流**: 每个客户端最多10个连接
- **重试策略**: 指数退避重试

### 错误处理标准

- **错误分类**: 网络错误、业务错误、系统错误
- **错误码**: 标准化的错误码体系
- **错误日志**: 详细的错误日志记录
- **错误恢复**: 自动恢复机制

## 监控标准

### 监控指标

- **服务可用性**: 服务在线状态和响应时间
- **性能指标**: CPU使用率、内存使用率、网络流量
- **业务指标**: 请求成功率、平均响应时间、并发连接数

### 告警机制

- **阈值告警**: 基于阈值的告警
- **趋势告警**: 基于趋势的告警
- **异常检测**: 基于机器学习的异常检测

## 版本控制

### 协议版本

- **版本号**: 使用语义化版本号(如1.0.0)
- **兼容性**: 向后兼容设计
- **版本协商**: 客户端和服务端版本协商机制

### 升级策略

- **平滑升级**: 支持无缝升级
- **回滚机制**: 支持快速回滚
- **兼容性测试**: 升级前进行兼容性测试

## 实施指南

### 客户端实现

1. **连接管理**: 实现WebSocket连接管理和重连机制
2. **消息处理**: 实现请求-响应模式和异步处理
3. **错误处理**: 实现统一的错误处理机制
4. **状态管理**: 实现客户端状态管理

### 服务端实现

1. **API实现**: 实现WebSocket和HTTP API
2. **服务管理**: 实现服务生命周期管理
3. **监控系统**: 实现服务监控和告警
4. **安全控制**: 实现认证和授权机制

## 测试标准

### 功能测试

- **单元测试**: 各个组件的单元测试
- **集成测试**: 组件间集成测试
- **端到端测试**: 完整流程测试

### 性能测试

- **负载测试**: 高负载下的性能测试
- **压力测试**: 极限条件下的压力测试
- **稳定性测试**: 长时间运行的稳定性测试

### 安全测试

- **渗透测试**: 安全渗透测试
- **漏洞扫描**: 自动化漏洞扫描
- **安全审计**: 定期安全审计

## 故障排查指南

### 常见问题

1. **连接失败**: 检查网络连接和服务状态
2. **服务启动失败**: 检查依赖服务和端口占用
3. **请求超时**: 检查服务负载和网络延迟
4. **认证失败**: 检查认证凭证和权限设置

### 日志管理

- **日志级别**: 支持DEBUG、INFO、WARN、ERROR级别
- **日志格式**: 标准化的日志格式
- **日志存储**: 日志文件和数据库存储
- **日志分析**: 日志分析和可视化工具

## 文档版本

- **版本**: 1.0
- **发布日期**: 2026-04-10
- **维护团队**: Tiandao系统架构团队
- **联系方式**: tiandao-team@example.com

---

**版权所有**: Tiandao认知意识矩阵系统 © 2026
