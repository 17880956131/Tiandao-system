# 平台感知自举与 AI 兜底补丁专项方案

> **状态**：🔵 设计中（2026-08-24 立项，**实现部分留待体系 AI 模型成长后自行完善**）
> **所属链路**：OS 系统侧能力延伸（衔接 `TiandaoOS多语言运行时层与执行抽象层专项方案`、`环境治理统一管理专项方案`、`多硬件并行接入专项方案`）
> **核心命题**：让"一个代码库"像 Windows 一样，能感知目标机器硬件/系统形态，自动自举为适配该平台的专属发行版——引擎为主、AI 兜底长尾硬件，补丁回流规则库。
> **关键决策（用户拍板，2026-08-23）**：
> - 四个方向 **全部整合**成一套机制（硬件检测机制 + 性能/状态画像 + AI 设计补丁 + 搭建运行环境）
> - 兜底机制采用 **混合：引擎为主 + AI 兜底**（确定性引擎覆盖主流，AI 只补长尾）
> - 平台范围取 **全 5 个**（server / desktop / mobile / embedded / cloud）——采用 **注册表 + 模板清单** 模式
> - AI 兜底执行位置**暂不定死**：设计为可插拔、默认本地优先的分层（先 OLLAMA/GGUF 本地，再云 API 或宿主侧卸载）

---

## 一、问题定义

当前系统的"AI 内核"形态是**一个代码库、一套装配**，但真实世界里硬件与形态千差万别：

1. **缺少多个面**：服务端（嵌入服务器）、嵌入式、移动端、桌面端——没有按平台分发的能力。
2. **没有类 Windows 的硬件兼容机制**：Windows 靠 PnP + 驱动后安装时自适应；我们缺"装入前先探测、再就地自举"的能力。
3. **长尾硬件无法覆盖**：确定性规则能覆盖主流 CPU/GPU，但遇到冷门 NPU / 异构加速卡 / 特殊指令集时束手无策，只能人工排障。
4. **环境搭建靠手工**：装依赖、选后端、调线程上限、配 device_role，全是分散的 `sys.platform` 分支 + 人工步骤。

**一句话**：目前平台差异散落各处（`sys.platform` 分支、手工装环境、零散配置），缺一个**统一的平台抽象 + 自举管道**。

---

## 二、方案 B（选定）：注册表驱动 + 引擎为主 + AI 兜底

### 2.1 核心思想

```
一个代码库 + 硬件/系统探测 → 自举为平台专属发行版
```

- **平台抽象**：新增 `Platform` 枚举 + 适配器接口（当前缺失——平台差异散落在 `sys.platform` 分支）。
- **自举管道**：`RuntimeBuilder` 流水线 `detect → profile → variant → build → execute`。
- **兜底**：确定性引擎处理主流；AI 补长尾；长尾解法回流规则库。

### 2.2 四个方向如何整合（用户决策：全部结合）

| 方向 | 在本方案中的落点 |
|---|---|
| ① 类 Windows 硬件检测机制 | `RuntimeBuilder.detect()` + `profile()`（复用 `scan_hardware()` / `DeploymentTierSelector.detect()`） |
| ② 按硬件性能/状态画像 | `HardwareProfile` 化 + 状态快照（复用 `HardwareCapability` / `HardwareProfile`） |
| ③ AI 设计相关补丁搭建运行环境 | `variant()` 的 AI 兜底分支：AI 生成平台解法 → 落地为补丁 | 
| ④ 自动搭建运行环境 | `RuntimeBuilder.build()` + `execute()`（复用 `EnvironmentSelfHealer` 的 diagnose/auto_heal） |

### 2.3 混合兜底机制（用户决策：引擎为主 + AI 兜底）

```
主流硬件 ──→ 确定性引擎（规则/模板/阈值）   ✅ 快、可控、可审计
   │
   ▼ 未命中规则（长尾/冷门/异常）
确定性引擎记录失败 + 采集上下文
   │
   ▼
AI 兜底：根据上下文生成平台解法（补丁/配置/降级链）
   │
   ├─→ 落地为补丁并记录
   └─→ 回流规则库入库（下次走引擎，不再走 AI）
```

**回流机制是闭环关键**：AI 生成一次解法 → 人工/自审确认 → 固化为规则或模板 → 此后该场景走确定性引擎。

---

## 三、架构设计

### 3.1 新增抽象

**`Platform` 枚举 + `PlatformAdapter` 接口**（目前缺失，是本次设计新增的核心抽象）：

```python
class Platform(str, Enum):
    SERVER = "server"
    DESKTOP = "desktop"
    MOBILE = "mobile"
    EMBEDDED = "embedded"
    CLOUD = "cloud"

class PlatformAdapter(Protocol):
    platform: Platform
    def detect(self) -> PlatformProfile
    def build_variant(self, profile, config) -> PlatformVariant
    def execute(self, variant) -> Any
```

### 3.2 `RuntimeBuilder` 自举管道

```
RuntimeBuilder.run() :
  detect()    → 探测系统/硬件/后端（引擎为主，失败采集上下文）
  profile()   → 生成 HardwareProfile / PlatformProfile（性能+状态画像）
  variant()   → 选平台变体模板（注册表 + 模板清单）；未命中 → 转 AI 兜底
  build()     → 实例化变体（加载模块子集 / 配置绑定 / 依赖自检）
  execute()   → 启动运行（失败走 EnvironmentSelfHealer 自愈）
```

### 3.3 5 平台注册表 + 模板清单

采用 **注册表**（平台 → 模板/规则集） + **模板清单**（每个平台下可复用的发行模板），规避 `if platform == "..."` 硬编码：

| 平台 | 注册表键 | 模板清单（示意） | 复用基础设施 |
|---|---|---|---|
| server | `platforms.server` | server/standard, server/lightweight, server/super | `DeploymentTier.SERVER/CLOUD`、`EnvironmentSelfHealer` |
| desktop | `platforms.desktop` | desktop/full, desktop/minimal | `DeploymentTier.DESKTOP`、`config_get`、`path_registry.yaml` |
| mobile | `platforms.mobile` | mobile/offline-shell, mobile/edge | `client/mobile`、`CrossDeviceBridge`、外接引擎 |
| embedded | `platforms.embedded` | embedded/micropython, embedded/bare | `MinimalKernel`、`DeploymentTier.EMBEDDED/MICRO` |
| cloud | `platforms.cloud` | cloud/venv, cloud/container | `configs/environment/`、`DeploymentTier.CLOUD` |

> 说明：注册表与模板均为**配置驱动**（落在 `configs/` 下），不写死代码；模板可被 AI 兜底增量补充。

---

## 四、可复用成果盘点（引擎为主的前提）

设计落地前先复现"引擎已经能做什么"，避免重复造轮子：

| 能力 | 位置 | 复用方式 |
|---|---|---|
| 硬件能力扫描 `scan_hardware()` / `HardwareCapability`（含 XPU/NPU/openvino 探测） | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | `RuntimeBuilder.detect()` 直接调用 |
| 部署层选择 `DeploymentTier`(MICRO/EMBEDDED/DESKTOP/SERVER/CLOUD/CLOUD_SUPER) / `DeploymentTierSelector.detect()` / `MinimalKernel` / `CrossDeviceBridge` | [_types.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/infra/deployment/_types.py) · [tier.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/infra/deployment/tier.py) | 平台分层直接沿用其 tier 语义 |
| 环境自愈 `EnvironmentSelfHealer`（diagnose → auto_heal，默认离线） | [healer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/world/environment/self/healer.py) | `RuntimeBuilder.execute()` 失败时兜底 |
| 多语言运行时层 `runtime_selector`（配置驱动探测/选择/分派/降级） | [TiandaoOS多语言运行时层与执行抽象层专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/TiandaoOS多语言运行时层与执行抽象层专项方案.md) | 跨语言执行层的既有先例，可平移到跨平台 |
| 配置驱动 `config_get()` + 配置中心 | `configs/system.yaml` · `configs/common/path/path_registry.yaml` · `configs/common/runtime/runtimes.yaml` | 平台注册表/模板清单放 `configs/` 保持一致 |
| 硬件探测工具 `detect_gpu/npu/cpu` | [hw_detector.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/hardware/hw_detector.py) | 细粒度硬件探测补充 |

**现状缺口**（本次设计要补齐的点）：
1. **平台抽象缺失**：`Platform` 枚举 + `PlatformAdapter` 接口不存在（平台差异散落 `sys.platform` 分支）。
2. **自举管道缺失**：没有 `RuntimeBuilder` 流水线把探测→画像→变体→构建→执行串起来。
3. **注册表 + 模板清单缺失**：`configs/platforms.yaml`（或等价）不存在。
4. **AI 兜底补丁链路缺失**：长尾硬件没有 AI 生成解法 + 回流入库的通道。

---

## 五、AI 兜底设计（本次不实施，先登记方案）

### 5.1 分层可插拔（执行位置不定死）

```
AI 兜底后端（pluggable）：
  layer 0  本地优先：OLLAMA 本地 / GGUF 端点（L12 本地离线优先 ✅）
  layer 1  云 API：仅显式 allow_online=True 时启用（沿用 EnvironmentSelfHealer 的离线纪律）
  layer 2  宿主侧卸载：把长尾解法派给更强的宿主（复用 CrossDeviceBridge / 协同计算占位）
```

- 采用**配置驱动 + 分层回退**（呼应 `EnvironmentSelfHealer` 默认离线、`allow_online` 显式才在线的既有约束）。
- 执行位置具体落点**待定**——用户拍板"不定死"，故本方案只登记分层思想，不锁实现。

### 5.2 回流闭环

```
AI 生成解法 → 自审/人工确认 → （可固化的）写入规则库 / 模板清单 → 下次走引擎
```

### 5.3 硬约束映射

| 硬约束 | 应用 |
|---|---|
| L8 动态激活 + 优雅降级 | 某平台探测失败 → log + 降级默认变体，不 crash |
| L12 本地离线优先 | AI 兜底默认本地（OLLAMA/GGUF），联网需显式开启 |
| L16 不新建框架 | 复用既有部署层/自愈器/运行时层，只加 `Platform` + `RuntimeBuilder` |
| 配置驱动 / 禁止硬编码 | 平台注册表 + 模板清单落 `configs/`，无 `platform ==` 硬编码 |
| L13 模块激活报告 | 每平台变体激活状态 + 失败原因逐项报告 |
| 用户：动态激活优先 | 探测→变体自动选择，AI 仅在引擎未命中时介入 |

---

## 六、实现范围与现状

**本次状态：🔵 设计中（仅记录方案，不实施）。**

**类别判定（为何留给未来）**：本方案属于「**研发方向确定性差 + 本就是模型系统/系统侧（类操作系统层）的一部分 + 现阶段无法完成**」这一类——它解决的问题是"一个代码库如何像操作系统一样感知硬件/系统形态"，天然是系统侧 OS 性质，且落地形态（注册表字段、AI 兜底后端、平台模板）在当前架构阶段**确定性不足**，无法现在就敲定。因此按用户指示，**实现部分留待体系 AI 模型成长后，由它自行判定并完善**；本文档仅作立项设计与指导思想沉淀。

待落地清单（登记，不在本周期执行）：
- [ ] `Platform` 枚举 + `PlatformAdapter` 接口
- [ ] `RuntimeBuilder` 自举管道（detect → profile → variant → build → execute）
- [ ] `configs/platforms.yaml`（平台注册表 + 模板清单）
- [ ] `RuntimeBuilder` 与 `EnvironmentSelfHealer` / `DeploymentTierSelector` / `scan_hardware()` 接线
- [ ] AI 兜底 `pluggable` 后端 + 回流入库通道

---

## 七、诚实边界

- 本文档为**设计沉淀**，非实现；所有类名/接口为设计草案，落地时以项目实际约定为准。
- AI 兜底的**执行位置/后端选型未定格**（用户拍板不锁死），此处仅登记分层思想；未来由体系自行裁决。
- `configs/platforms.yaml` 等配置文件的字段结构**未定稿**，落地时需与 `path_registry.yaml` / `runtimes.yaml` 现有风格对齐。
- 方案 B 的"回流闭环"依赖自审/人工确认机制，其自动化程度未评估，落地时需权衡。

---

## 八、登记

- 本文档登记至 `docs/design/全文档联动索引.md`（§1.2 功能域表新增行：OS 系统侧平台感知自举）。
- 项目记忆已追加。
