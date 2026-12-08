# P474 音频感知 API 路由缺失修复专项（"喊他听不见"链路打通）

> 专项编号：P474 ｜ 日期：2026-10-03 ｜ 状态：✅ 修复完成并验证
> 关联：P465（记录 /api/audio/perception 404 待修）、P468（语音链路诊断）、P469（感知/表达本能）

## 一、问题背景

前端多组件（hud_components / workstation_components / perception_subscriptions /
parameter_pass 配置引用）**高频轮询 `/api/audio/perception`**，但后端返回 **404**。
这是 P465 已记录的待修问题，也是用户"喊他听不见"的技术根因之一（前端拿不到音频感知状态）。

## 二、根因定位（确凿）

1. **`stream.py` L118-119** 从 `common.L4_0_engines.api.core_modules.stream_server_routes_api`
   导入 `audio_perception` ——但 **`stream_server_routes_api.py` 模块不存在**（Glob 确认）
2. → 导入失败 → 走 `except ImportError` → `audio_perception = None`
3. → 路由未注册 → 前端轮询 `/api/audio/perception` 返回 **404**
4. 全 src grep：`audio_perception` 函数**无任何定义**（API 完全缺失）

**但音频感知引擎完整存在**：`AudioPerceptionLoop`（`audio.py`）能读麦克风→STT→
存储 `latest_text`/`latest_features`，有 `get_state()`；模块级单例
`AUDIO_PERCEPTION = AudioPerceptionLoop()`（`audio.py` L872）。

**结论**：感知引擎在，对外 API 路由缺失 → 前端拿不到感知状态。

## 三、修复执行（✅）

在 `console_routes.py`（`@app.route` 注册模式，参照 P467 web_fetch）新增两个路由：

1. **`GET /api/audio/perception`**：导入 `AUDIO_PERCEPTION` 单例 → 返回 `get_state()`
   （感知状态：latest_text / features / running 等），异常降级不阻断
2. **`POST /api/audio/perception/start`**：启动音频感知循环（bind+start），
   对应 perception_subscriptions 的 start 端点

## 四、验证（✅ 确凿）

服务端重启（PID 116140，7860 监听）后实测：

```
GET  /api/audio/perception       → HTTP 200
     {"cycles":0,"features":{},"latest_text":"","running":false,"status":"ok","type":"audio_perception"}
POST /api/audio/perception/start → HTTP 200
     {"running":true,"status":"ok"}   ← 感知循环已启动
py_compile console_routes.py 通过
```

**前端轮询 404 已消除**，"喊他听不见"的 API 链路打通。

## 五、方法论沉淀

- **感知引擎 ≠ 感知 API**：AudioPerceptionLoop 引擎一直存在且在 `audio.py` L872 有单例，
  但对外 API 路由缺失 → 前端拿不到，能力"隐形"。
- **"喊他听不见"链路**：感知引擎（读麦克风→STT→感知状态）已有，缺的是暴露层。
  修复 = 把感知状态通过 API 暴露给前端（P469 感知/表达本能）。
- **P465 待修闭环**：`/api/audio/perception` 404 → 已修复为 200。
- **关联待办**：`/ws/screen` 400（P461 已知，dashboard.py 仅打印文案未注册路由）仍待修。
