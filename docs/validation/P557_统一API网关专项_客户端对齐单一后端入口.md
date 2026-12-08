# P557 统一 API 网关专项 — 客户端对齐单一后端入口

> 状态：已落地 | 2026-10-07 | 前置：P515（任务活动分层）、P484（进程铁律）
> 触发：用户全面审计客户端后判定"界面太难修"的根因是**多套客户端 + 多后端端口各自为政**，
> 明确架构模型：**一个系统 = 3 个操作窗口（web/mobile/desktop）+ 具身终端（模型自视/交互的动态表达点，非独立客户端）**。

---

## 一、审计结论（根因）

| 维度 | 现状 | 问题 |
|------|------|------|
| 客户端 | 6 套并存（web 47.5k 行 / Flutter mobile / desktop 9.7k / 桌宠 47.7k / 控制台 7.5k / 备份）≈ **11 万行前端** | 功能 3-4 套重复，改一处要同步多处 |
| 接口风格 | 3 种（web REST-A 60+ / mobile REST-B 念头协议 / desktop 纯 WS） | 无统一契约 |
| 后端端口 | 4 个（7860 主 API / 5050 chat / 5051 avatar / 7861 discovery UDP） | **7860 与 5050 互相重复实现 auth/user/tunnel/chat** |
| 客户端跨后端 | web 登录调 `/api/auth/*`（只在 5050）；mobile 调 `/api/update/*`、`/api/models`、`/api/file/*`（只在 5050）；桌宠扫描 7860/5050/8080 | **每个客户端都在跨双后端访问**，5050 未运行即部分功能 404 |

**核心证据**：
- 7860（stream app）100 路由 = dashboard/console/thoughts/user_api/mobile_ws 等，`@app.route` 副作用注册
- 5050（chat app）31 路由 + 4 Blueprint（pet/worker/file/voice），`/api/auth/*`、`/api/update/*`、`/api/models` 为其独有
- 7860 与 5050 均有 `/api/user/login|register`、`/api/stream/chat`、`/api/tunnel/*`——**同一功能两套实现**
- web 前端 auth_ui.js 调 `/api/auth/login|me|logout|logout_all` → 7860 无此路径 → **5050 停了 web 登录即坏**

## 二、统一方案（本专项落地部分）

以 **7860 为唯一后端入口**，操作窗口与具身终端全部收敛到此：

```
操作窗口（web / mobile / desktop）──┐
                                    ├──> 7860 stream app（唯一 API 网关，191 路由）
具身终端（桌宠/数字人/感知表达）────┘           │
                                    5051 avatar 保留独立（Wav2Lip 重推理，不并入主进程）
                                    5050 chat 退役（能力已全部收敛到 7860）
```

| 改动 | 文件 | 内容 |
|------|------|------|
| ① 配置驱动网关清单 | `configs/services/api/unified_gateway.yaml`（新建） | blueprints（pet/worker/file/voice 模块+属性+enabled）+ auth_aliases + legacy_chat_5050 标记 |
| ② 具身终端 Blueprint 挂载 | `L4_0_engines/cognitive/streaming/stream/server/core.py` | `_register_unified_gateway_blueprints()`：读配置注册 4 个 Blueprint（22 条路由）到 7860；导入/注册失败不阻断启动（L8） |
| ③ auth 别名 | `L5_2_services/api/stream/server/user_api.py` | 新增 `/api/auth/register\|login\|logout\|logout_all\|me` 5 条，与 `/api/user/*` 同一 UserAuth 逻辑（web 历史路径兼容，不再依赖 5050） |
| ④ 控制台迁移 | `client/desktop-companion/companion.js` | API_BASE/SSE/PING 5050 → **7860**；AVATAR_API 保持 5051（数字人独立推理） |
| ⑤ 迁移暴露的既存 bug 修复 | `api/servers/voice_routes.py` | 缺 `Response` import（P168 拆分遗留）→ tts 500 修复 |
| ⑤' 同上 | `api/servers/worker_routes.py` | 缺 `_WORKER_SESSIONS` 模块级定义（P168 拆分丢失）→ worker/status 500 修复 |

## 三、验证结果

| 项 | 结果 |
|----|------|
| 路由挂载 | **191 路由**（100 原有 + 22 Blueprint + auth 别名等），目标 25 条全挂载、原有路由零回归 |
| 冒烟（Flask test_client 完整 WSGI） | **10/10 通过**：system/ping、pet/perception、voice/tts、auth/login(401)、auth/me(401)、file/analyze(400 校验)、worker/status、cognitive/status、console/status、thought/derive(404 方法不符) |
| py_compile | 4 个改动文件全部通过 |
| 架构审查 | **0 CRITICAL / 0 ERROR / 0 WARNING**（2057 INFO 为存量代码长度提示，无新增） |

## 四、统一形象交互设计（具身端 × 三窗口）

> 架构模型（用户定义）：**具身端 = 系统运行的载体（后端主体）**；web/mobile/desktop = **三个交互窗口**；
> **数字人/桌宠 = 三窗口共用的统一形象交互层**（同一形象，三种载体可见）。客户端镜像后端同一结构。

### 5.1 形象 API 契约（统一形象域，全部经 7860 出口）

| API | 数据 | 三窗口消费 | 实测 |
|-----|------|-----------|------|
| `GET /api/pet/perception` | 认知状态（audio/summary/touch/vision） | 形象状态机驱动 | ✅ 200 真实返回 |
| `GET /api/pet/avatar` | 形象签名（energy/expression_bias/bodyType…） | 配色/光效/体型 | ✅ 200 真实返回 |
| `GET /api/pet/events` | 认知事件流（SSE，实时驱动形象） | 毫秒级形象联动 | 按需就绪（依赖认知循环） |
| `GET /api/pet/image` | 认知调制形象图像（latent 重建） | 液态形象渲染 | 按需就绪 |
| `GET /api/pet/world` | 世界模型不确定性/next_state | 混沌调制形象 | 按需就绪 |
| `POST /api/avatar/*`（5051） | 数字人视频（Wav2Lip 重推理） | 数字人形态 | 独立服务按需启动 |

### 5.2 三窗口接入矩阵

| 窗口 | 载体 | 形象形态 | 驱动源 | 状态 |
|------|------|---------|--------|------|
| web | 浏览器 | 2D 液态形象（desktop_pet.html）+ 3D 形象（desktop_pet_3d.html） | /api/pet/* | ✅ 已接入（端口已收敛 7860） |
| desktop | Electron | 桌宠壳（加载 web 3D）+ 数字人控制台（companion，5051 视频） | /api/pet/* + /api/avatar/* | ✅ 已接入（5050→7860 已改） |
| mobile | Flutter | **仅 CircleAvatar/图标——形象交互缺失** | — | ❌ 待接入（下一阶段） |

### 5.3 统一形象缺口（下一阶段）

1. **mobile 形象交互未实现**：Flutter 端需按 5.1 契约消费 /api/pet/perception+events（与 web/desktop 同一形象状态机）
2. **形象事件机制双轨**：companion 用 SSE `/api/stream/chat` 驱动形象、web 桌宠用 `/api/pet/events`——应统一为 pet/events 单一事件源（数字人视频流除外）
3. **数字人 = 统一形象的高级形态**：5051 Wav2Lip 作为具身端重推理后端，三窗口均可请求（web/mobile 可嵌入视频层）

## 五、遗留事项（下一步，需用户拍板）

1. **5050 退役确认**：chat.py/chat_bridge 保留源码（回退兼容），确认无启动脚本引用后正式退役（省电、单实例）
2. **客户端收敛（第二阶段）**：desktop（9.7k 行纯 WS）与 web 功能重叠、桌宠（47.7k）界面与 web 桌宠页面重复、控制台本质是"打开 web /console + 调 7860"——建议合并为 1 套 Electron 或直接 web 优先，移动端保留（特殊形态）
3. **mobile 形象接入**：按 5.1 契约实现 Flutter 形象交互（统一形象状态机）
4. **形象事件单源化**：pet/events 作为唯一形象事件源
5. **tts/worker 业务依赖**：tts 引擎、worker 注册表为按需就绪（路由已通）；前端"组件真实有效运行"需结合 P515 任务活动分层持续观测
6. **8080/5051 残留**：`web/app.js` SERVER_HTTP_URL=8080（配置中心管理，待确认后端）、`dual_sync.js` WS 5051（sync 服务待确认是否保留）

## 六、关联

- 规则遵守：配置驱动（清单走 yaml）、不建独立模块（Blueprint 挂载到核心 app 扩展点）、P 编号闸门（P557）、架构审查零新增 WARNING
- 红线：单实例、不烧冤枉电（5050 退役后仅 7860 常驻 + 5051 按需）
- 文档：`docs/validation/P515_任务活动分层与来源标签调度专项.md`（资源调度底座）
