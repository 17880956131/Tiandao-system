# 天道认知系统 - 部署指南

> **文档版本**：v2.1.0
> **更新日期**：2026-06-22

## 概述

天道认知系统支持多种部署方式，从开发到生产，从自用到共享，一站式解决！

## 前置依赖

在部署前，请确保已安装以下外部依赖：

| 依赖 | 用途 | 安装脚本 |
|------|------|----------|
| **Tesseract OCR** | 屏幕文字识别 | `scripts/install_external_deps.py` |
| **pyautogui** | 自动化操作 | pip |
| **mss** | 屏幕捕获 | pip |
| **pyperclip** | 剪贴板操作 | pip |
| **WSL2 + Xvfb** | 虚拟桌面（可选） | 见下文 |

### 安装外部依赖

```bash
# 运行自动安装脚本
python scripts/install_external_deps.py

# 验证安装
python scripts/check_env.py
```

### 可选：安装WSL2虚拟桌面组件

```bash
# 在WSL2 Ubuntu中执行
sudo apt-get update && sudo apt-get install -y xvfb x11vnc fluxbox xdotool tesseract-ocr tesseract-ocr-chi-sim
```

## 部署方式对比

| 方式 | 适用场景 | 别人接入方式 | 优点 |
|------|---------|------------|------|
| API服务 | 多人使用 | HTTP/WebSocket调用 | 无需安装，即用即走 |
| Docker容器 | 自托管 | 拉取镜像运行 | 环境一致，一键部署 |
| 本地SDK | 深度集成 | pip install | 完全控制，可二次开发 |

---

## 1️⃣ 方式一：API服务部署（推荐）

### 快速启动

```bash
# 开发模式
python scripts/run.py api --port 5000 --mode development --debug

# 生产模式
python scripts/run.py api --port 5000 --mode production
```

### 直接启动API服务

```bash
python deployments/api_service.py --host 0.0.0.0 --port 5000 --mode production
```

### API端点说明

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/analyze` | POST | 图像分析 |
| `/draw` | POST | 画图 |
| `/learn` | POST | 在线学习 |
| `/export` | GET | 导出知识库 |
| `/system/info` | GET | 系统信息 |

### 别人如何接入你的API服务

只需要3行代码！

```python
# 1. 安装依赖
pip install requests

# 2. 创建客户端
from examples.client_example import CognitiveClient
client = CognitiveClient("http://your-server.com:5000")

# 3. 开始使用
result = client.draw("苹果", "写实")
print(result)
```

完整示例代码见 `examples/client_example.py`

---

## 2️⃣ 方式二：Docker容器部署（一键部署）

### 构建和运行

```bash
# 构建镜像
docker build -t tiandao-cognitive .

# 运行容器
docker run -d -p 5000:5000 --name tiandao-cognitive tiandao-cognitive

# 或者使用 docker-compose
docker-compose up -d
```

### Docker Compose

```bash
# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止服务
docker-compose down
```

### 别人如何使用

```bash
# 拉取你的镜像
docker pull your-registry/tiandao-cognitive

# 运行
docker run -d -p 5000:5000 your-registry/tiandao-cognitive
```

---

## 3️⃣ 方式三：本地SDK（pip安装）

### 安装

```bash
# 从源码安装
pip install -e .

# 或者正常安装
pip install .
```

### 使用

```python
from deployments import create_service

# 创建服务
service = create_service(mode="development")

# 使用
result = service.process({'action': 'draw', 'concept': '苹果'})
print(result)
```

---

## 开发与生产环境统一

### 环境变量

```bash
# 开发环境
export COGNITIVE_ENV=development

# 生产环境
export COGNITIVE_ENV=production
```

### 配置路径

- 开发环境：`data/models/dev/`, `data/dev/`
- 生产环境：`data/models/prod/`, `data/prod/`

### 统一启动

```bash
# 开发模式
python scripts/run.py dev

# 生产模式 - API服务
python run.py api --port 5000 --mode production
```

---

## 快速开始（5分钟）

### 1. 安装依赖

```bash
pip install numpy flask flask-cors opencv-python
```

### 2. 启动服务

```bash
python scripts/run.py api --port 5000 --mode development
```

### 3. 测试API

```bash
# 健康检查
curl http://localhost:5000/health

# 画图
curl -X POST http://localhost:5000/draw \
  -H "Content-Type: application/json" \
  -d '{"concept": "苹果", "iterations": 20}'
```

---

## 核心优势

### 传统方式 vs 天道系统

| 维度 | 传统方式 | 天道系统 |
|------|---------|---------|
| 部署方式 | 需要下载整个项目 | pip install 或 HTTP调用 |
| 环境配置 | 需要配置复杂环境 | 开箱即用 |
| 更新方式 | 重新下载安装 | 服务端更新，客户端透明 |
| 数据安全 | 数据在本地 | 可选本地或云端 |
| 认知涌现 | 无 | 目标与执行双向对齐 |

### 认知与执行的双向对齐

```
目标状态（想象） ←→ 认知状态 ←→ 执行状态（画布）
     ↓                   ↓                   ↓
动态调整            双向对齐             逐步修正
     ↓                   ↓                   ↓
     └────────→   认知涌现   ←────────┘
```

---

## 目录结构

```
tiandao-system/
├── deployments/              # 部署模块
│   ├── __init__.py          # 模块初始化
│   ├── config_manager.py    # 统一配置管理
│   ├── unified_deployment.py # 统一认知服务
│   └── api_service.py        # RESTful API服务
├── examples/
│   └── client_example.py     # 客户端示例
├── docs/
│   └── DEPLOYMENT.md         # 本文档
├── scripts/run.py                    # 统一启动脚本
├── setup.py                  # pip安装配置
├── Dockerfile               # Docker镜像配置
└── docker-compose.yml       # Docker Compose配置
```

---

## 相关文档

- [架构设计](./ARCHITECTURE.md)
- [具身执行系统](./EMBODIED_EXECUTION_SYSTEM.md)
- [轻量认知系统](./LIGHTWEIGHT_COGNITIVE_SYSTEM.md)
- [功能实现审查清单](../.trae/rules/CHECKLIST_IMPLEMENTATION.md)

---

## 总结

天道认知系统的部署方式：

1. **API服务** - 最简单，别人只需3行代码调用
2. **Docker容器** - 自托管，环境一致
3. **本地SDK** - 深度集成，完全控制

开发与生产环境统一，无需修改代码！
