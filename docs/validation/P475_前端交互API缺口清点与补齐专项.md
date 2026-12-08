# P475 前端交互 API 缺口清点与补齐专项（与白龙马前端表现差距的根源）

> 专项编号：P475 ｜ 日期：2026-10-03 ｜ 状态：✅ 差距定位 + 语音/感知 API 已补齐
> 关联：P474（audio_perception 修复）、P468（语音链路）、P469（感知/表达本能）

## 一、问题背景（用户对比白龙马项目）

用户对比白龙马架构开发的"寄生虫 Japlos"，问：**为什么它前端表现、项目端表现、
模型的交互能力和本能表达，和天道差距这么大？**

## 二、差距根源（确凿实证，非泛科普）

### 2.1 差距的本质

| | 白龙马/Japlos | 天道系统 |
|--|--------------|---------|
| 设计取向 | **表现优先**：前端能看能动，所有能力为"被看见"服务 | **后端优先**：引擎庞大，暴露层缺失 |
| 交互链路 | **最小闭环**：感知→理解→回应即时打通 | 链路断点：感知/语音 API 缺失 |
| 本能 | **全开**：核心能力默认激活 | 被关/未接通：kv_quant/sensor 曾关 |

**差距不在模型能力，在表现层完整度 + 链路闭环度 + 本能激活度。**

### 2.2 API 缺口实测（20 个前端配置引用）

前端通过 parameter_pass / perception_subscriptions / hud / workstation /
mobile_components 配置引用交互 API。**实测服务端（PID 118576）：**

- **可用 9 个**：/api/status、/api/system/ping、/api/system/status、
  /api/audio/perception、/api/brain/status、/api/frontend|workstation|hud/config、/api/tunnel/status
- **失效 11 个（10×404 + 1×ERR）**：/api/speech/latest、/api/perception/status、
  /api/camera/status、/api/stream/chat、/api/cognitive/execute、/api/desktop/execute、
  /api/tunnel/start(ERR)、/api/tunnel/stop、/api/sessions、/api/stream/status、/api/system

**根因**：`stream.py` 从**不存在的** `stream_server_routes_api.py` 导入
speech/audio/perception/learn/tunnel/trainer 等一批路由函数 → 导入失败 → None →
路由未注册 → 前端引用这些 API 的组件全部 404/失效。
**→"界面是空的、连接不上报错"的根源，也是与白龙马前端差距的实证。**

## 三、本轮修复（✅ 语音+感知核心已补齐）

在 `console_routes.py` 新增路由（复用 AUDIO_PERCEPTION 单例 + TTS 引擎）：

| 路由 | 返回 | 实测 |
|------|------|------|
| `GET /api/speech/latest` | 语音最近识别文本 + TTS 可用性 | ✅ HTTP 200（tts_available:true） |
| `GET /api/perception/status` | 感知状态聚合（features/识别文本） | ✅ HTTP 200 |
| `GET /api/audio/perception` | 音频感知状态（P474 已修） | ✅ HTTP 200 |

**"喊他听不见"链路完整**：感知引擎（AudioPerceptionLoop 读麦克风→STT）+ TTS 引擎
（TTSVoiceAdapter，tts_available:true）均通过 API 暴露。

## 四、剩余缺口与下一步优化方向

**剩余失效 9 个**（前端仍空/报错的组件）：
- 交互执行：/api/stream/chat、/api/cognitive/execute、/api/desktop/execute
- 感知硬件：/api/camera/status
- 隧道/会话：/api/tunnel/start(ERR)、/api/tunnel/stop、/api/sessions
- 系统/流：/api/system、/api/stream/status

**优化方向（表现层补齐，让前端真实可见可交互）**：
1. 补齐交互执行 API（chat/cognitive/desktop execute）——模型交互能力
2. 补齐感知硬件 API（camera/status）——视觉感知
3. 补齐隧道/会话/流 API
4. 全部对齐 P469 本能-技能治理（感知/表达本能强制开，交互技能按需激活）

## 五、方法论沉淀

- **表现层是差距分水岭**：后端引擎再强，暴露层（API/路由）缺失→前端看不见→
  "感觉差一大截"。白龙马表现优先，天道需补暴露层。
- **一个模块缺失连累整批**：stream_server_routes_api.py 不存在→speech/audio/perception/
  learn/tunnel/trainer 一批 API 全失效。修复 = 逐个实现/从真实引擎接线。
- **能力隐形**：AudioPerceptionLoop/TTSVoiceAdapter 引擎一直在，缺暴露层才"听不见"。
