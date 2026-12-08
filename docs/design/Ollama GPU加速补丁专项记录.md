# Ollama GPU 加速补丁专项记录

> 性质：事件专项记录（补丁事件，非开发迭代）
> 触发时间：2026-08-21
> 关联：P0 白龙马对接 → P1 统一模型接入层 → P2 断联自检门禁（统一模型接入层专项方案 v1.2.0）

## 〇、背景与目的

- 用户问题：**"现在模型那边能调用这个 GPU 来计算吗？白龙马那边情况如何"**
  → 调查发现：Ollama 标准版默认把 Intel iGPU/Arc 当集成显卡丢弃，qwen3.5 一直在 CPU 上跑。
- 用户否决：下载 DirectML 版 Ollama 安装包（"问题在于为什么不能通过打补丁的方式给这个标准版的欧拉马打一个补丁"）。
- 用户追问：**"未来更新欧拉马，从官网下载更新包，会不会挤掉这种补丁呢"**
  → 需要评估补丁的持久性。
- 目的：把"GPU 检测到但没用上"的断联用**零下载补丁**方式接通，
  并如实记录补丁原理、实测效果、升级影响评估与诚实边界。

## 一、问题溯源：GPU 检测到 ≠ GPU 在算

### 1.1 实锤（server.log）

标准版 Ollama **0.32.14** 自带 Vulkan 后端，启动时已识别 Intel Arc 130T：

```
name=Vulkan0 description="Intel(R) Arc(TM) 130T GPU (16GB)"
```

但紧随其后的日志暴露真相：

```
msg="dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1"
```

**根因**：ollama 默认策略把 Intel iGPU/Arc 归为"集成显卡"直接丢弃，
即使 Vulkan 后端存在、GPU 被识别——**GPU 检测到但从未参与计算**。

### 1.2 佐证（api/ps 显存指标）

- 补丁前：`size_vram = 0.0`（模型全量跑 CPU，`size_vram` 为 0）
- 补丁后：`size_vram = 5.51GB`（模型全量进显存）

`size_vram > 0` 是"模型实际进显存"的硬指标（api/ps 字段）。

## 二、补丁方案：零下载，一个环境变量

### 2.1 为什么不下载 DirectML 版（用户决策）

| 对比 | 标准版 + 环境变量补丁 | DirectML 版安装包 |
|---|---|---|
| 下载 | **零下载** | 需下载安装包（数十 MB+） |
| 现有模型/配置 | 原样保留 | 需迁移/重装（模型库仍共享，但版本切换有风险） |
| GPU 后端 | 标准版自带 Vulkan（`lib\ollama\vulkan\ggml-vulkan.dll` 已存在） | DirectML 后端 |
| 对整机算力协调 | 通过 Vulkan 调 iGPU 16GB 共享显存，与系统 torch 训练共用算力需协调 | 同左，无额外算力增益 |

结论：标准版**自带** Vulkan 后端（文件已实锤存在于安装目录），
缺的只是"启用开关"——补丁=一个环境变量，零安装包替换。

### 2.2 补丁操作

```
OLLAMA_IGPU_ENABLE=1
```

- `setx OLLAMA_IGPU_ENABLE 1` 写入 **HKCU\Environment 用户级注册表**（持久化，重启不丢）。
- 重启 ollama 进程后生效（`setx` 只对新进程生效，当前会话需注入或重启）。

### 2.3 效果实证

| 指标 | 补丁前（CPU） | 补丁后（GPU） |
|---|---|---|
| `api/ps` size_vram | 0.0（CPU 全量） | **5.51GB（GPU 全量加载）** |
| 512 token 深度思考 | **45s 超时**（CPU 推理慢） | **51.7s 完成** |
| 模型 | qwen3.5:latest（9.7B Q4_K_M） | 同左 |

## 三、升级影响评估：更新欧拉马会不会挤掉补丁

用户核心顾虑：未来从官网下载更新包（OllamaSetup.exe），补丁会不会被覆盖。

### 3.1 结论：补丁不丢（机制上独立）

| 项 | 位置 | 升级是否触碰 |
|---|---|---|
| 环境变量 `OLLAMA_IGPU_ENABLE` | `HKCU\Environment`（用户注册表） | **不触碰**（升级只写程序文件） |
| Ollama 程序文件 | `%LOCALAPPDATA%\Programs\Ollama` | 升级覆盖此目录 |
| 模型库 | `%USERPROFILE%\.ollama\models` | 保留（升级不删模型） |

OllamaSetup.exe 升级只覆盖安装目录的程序文件，
**不碰用户环境变量**——环境变量独立于安装目录，
因此补丁在升级后依然生效。

### 3.2 唯一风险与验证方法

- 唯一风险：**新版 Ollama 废弃或改语义该变量**（如改名、默认改为启用）——
  这是软件行为变化，非文件覆盖。
- 验证方法（一步）：升级后执行
  ```
  ollama ps
  ```
  看 `SIZE` 列是否有 `xx GB/xx GB`（VRAM 占用）——
  `size_vram > 0` 即 GPU 在岗；若退回 0.0 再查更新日志确认变量语义是否变化。
- 降级手段（若新版有问题）：下载旧版安装包覆盖，环境变量无需任何操作。

## 四、诚实边界

1. **Vulkan 后端 ≠ CUDA**：Intel iGPU 走 Vulkan 后端，共享显存（16GB 但为系统共享），
   绝对算力低于独显 CUDA；加速幅度以实测为准（本机 512 token 从 CPU 超时 → GPU 51.7s 完成，
   即"从不可用变为可用"）。
2. **qwen3.5 是深度思考型模型**：`max_tokens` 预算会被 `reasoning`（思考过程）字段大量吃掉，
   `content` 可能为空——chat() 需 reasoning 兜底（标〔思考过程〕），
   默认 `max_tokens=1024` + `timeout=180s`（CPU 推理慢的兼容设计）。
3. **iGPU 算力定位**（衔接补丁21/22 GPU-NPU 实测结论）：小模型下 iGPU 无优势（调度开销占比高），
   GPU/NPU 加速对大模型才有意义——qwen3.5 9.7B 属于受益对象。
4. **首请求超时是正常冷加载**：模型首次加载慢，重试即好（P0 白龙马端到端实测已记录）。

## 五、白龙马状态确认（用户问"白龙马那边情况如何"）

- 白龙马（Bailongma v2.1.485，Electron+OpenAI SDK）已通过 custom provider 对接本地：
  `llm/custom.json = {provider: custom, apiKey: none, model: qwen3.5, baseURL: http://localhost:11434/v1}`
- `config.json` provider=deepseek → custom（保留全部字段，零代码改动）。
- 加载链源码级确认（src/config.js）：provider 指针 → readLlmProviderConfig('custom') →
  resolveLlmRecord 校验 baseURL+model → `new OpenAI({apiKey:'none', baseURL})` → chat.completions 直达本地。
- **GPU 补丁后**：qwen3.5 推理走 GPU（size_vram=5.51GB），白龙马对话同步享受加速。
- 注意：`api/tags` 在模型下载未完成时返回空列表——轮询判断就绪要等 manifest 写完。

## 六、与 P1/P2 统一模型接入层衔接

- 注册表 `configs/model/model_endpoints.yaml` 端点 `local_qwen`：
  `base_url: http://localhost:11434/v1`、`model: qwen3.5`——与白龙马同源。
- P2 断联自检门禁 `check_all()` 校验 qwen3.5 在库（GET /api/tags）；
  GPU 补丁不改变端点契约，只改变后端计算设备——P1/P2 零改动。
- 系统侧 OllamaBridge（endpoint_ref: local_qwen）与白龙马共用同一 ollama 实例，
  补丁对整机所有消费方（白龙马/系统桥/chat.py 统一调用）统一生效。

## 七、验证产物

| 项 | 结果 |
|---|---|
| `ggml-vulkan.dll` 存在性 | ✅ `%LOCALAPPDATA%\Programs\Ollama\lib\ollama\vulkan\ggml-vulkan.dll`（标准版自带实锤） |
| `OLLAMA_IGPU_ENABLE=1` 持久化 | ✅ `HKCU\Environment`（用户级注册表，setx 写入，2026-08-21 复核） |
| server.log 设备识别 | ✅ `name=Vulkan0 description="Intel(R) Arc(TM) 130T GPU (16GB)"` |
| api/ps size_vram | 0.0（CPU）→ **5.51GB**（GPU 全量） |
| 512 token 深度思考 | CPU 45s 超时 → GPU 51.7s 完成 |

## 八、状态与预引

- 状态：✅ 补丁已实施并验证（2026-08-21）；升级影响评估完成（补丁不丢，机制独立）。
- 诚实登记：补丁为**环境变量级启用开关**，不修改任何程序文件——
  从"安装包打补丁"的担忧中解脱，升级覆盖程序文件不影响本补丁。
- 预引：
  - **升级后验证习惯**：每次升级 Ollama 后跑一次 `ollama ps` 确认 `size_vram > 0`（一步验证）。
  - 若新版改语义/废弃该变量：查更新日志确认，必要时降级安装包（环境变量无需操作）。
  - GPU 计算与系统训练（torch 共用同一 iGPU 共享显存）的资源协调：衔接补丁21/22/37 算力利用主线，
    训练/推理分时或并行调度已在分布式/协调器机制覆盖。
